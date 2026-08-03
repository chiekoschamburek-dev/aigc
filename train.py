"""
train.py — AIGC 文本检测模型训练管道

流程:
    1. 参数解析 / 配置加载
    2. 随机种子固定 + 设备选择
    3. 特征预计算 (FeatureExtractor) + 标准化 (FeatureNormalizer) + 磁盘缓存
    4. 数据集划分 (train / val) + DataLoader
    5. 模型 / 优化器 / 损失 / 调度器 初始化
    6. 训练循环 + 验证循环 + Checkpoint 保存
    7. 最终评估与报告

用法:
    python train.py --train_path data/train.jsonl \
                    --model_name distilbert-base-uncased \
                    --epochs 10 \
                    --batch_size 16 \
                    --lr 2e-5 \
                    --feature_cache features.npy
"""

import argparse
import json
import os
import random
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torch.optim import AdamW
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.model_selection import StratifiedShuffleSplit

from dataset import AIGCDataset, AIGCDataCollator, IGNORE_INDEX
from feature import (
    FeatureExtractor,
    FeatureNormalizer,
    load_feature_cache,
    save_feature_cache,
)
from model import AIContentDetector, AIGCLoss

# ──────────────────────────────────────────────
# 工具函数
# ──────────────────────────────────────────────


def set_seed(seed: int):
    """固定随机种子以保证可复现."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """自动选择可用设备."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_jsonl_texts(path: str) -> List[str]:
    """从 JSONL 中提取所有 text 字段."""
    texts = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                texts.append(json.loads(line)["text"])
    return texts


def load_jsonl_labels(path: str) -> List[int]:
    """从 JSONL 中提取所有 label 字段."""
    labels = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                labels.append(json.loads(line)["label"])
    return labels


# ──────────────────────────────────────────────
# 特征预计算 (带缓存)
# ──────────────────────────────────────────────


def get_or_compute_features(
    texts: List[str],
    cache_path: Optional[str] = None,
    device: Optional[torch.device] = None,
    force_recompute: bool = False,
) -> Tuple[np.ndarray, FeatureNormalizer, FeatureExtractor]:
    """
    提取并标准化特征, 带磁盘缓存.

    Returns:
        (features_normalized, normalizer, extractor)
    """
    extractor = FeatureExtractor(device=str(device) if device else None)

    # ── 尝试从缓存加载原始特征 ──
    raw_cache = None
    if cache_path and os.path.exists(cache_path) and not force_recompute:
        raw_cache, reason = load_feature_cache(
            cache_path,
            texts=texts,
            expected_feature_dim=len(FeatureExtractor.FEATURE_NAMES),
            expected_feature_names=FeatureExtractor.FEATURE_NAMES,
            expected_metadata=extractor.get_cache_metadata(),
        )
        if raw_cache is not None:
            print(f"  [缓存命中] 从 {cache_path} 加载特征, shape={raw_cache.shape}")
        else:
            print(f"  [缓存失效] {cache_path} ({reason}), 将重新计算")
    else:
        reason = None

    if raw_cache is None:
        # ── 提取特征 ──
        print(f"  [提取] 正在计算 {len(texts)} 条文本的 13 维 fingerprint 特征 ...")
        t0 = time.time()
        raw_cache = extractor.extract_batch(texts, show_progress=True)
        print(f"  [完成] 耗时 {time.time() - t0:.1f}s, shape={raw_cache.shape}")

        # 保存到缓存
        if cache_path:
            save_feature_cache(
                cache_path,
                raw_cache,
                texts=texts,
                feature_names=extractor.FEATURE_NAMES,
                extra_metadata=extractor.get_cache_metadata(),
            )
            print(f"  [缓存] 特征已保存至 {cache_path}")

    # ── 标准化 ──
    # 注意: 此处只返回原始特征, 由外部在训练集上 fit/transform
    normalizer = FeatureNormalizer()
    return raw_cache, normalizer, extractor


# ──────────────────────────────────────────────
# 评估函数
# ──────────────────────────────────────────────


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: AIGCLoss,
    device: torch.device,
    prefix: str = "val",
) -> Dict:
    """
    完整评估模型在给定 DataLoader 上的性能.

    Returns:
        dict: loss, accuracy, f1, 以及各子任务准确率
    """
    model.eval()
    total_loss = 0.0

    all_labels, all_preds = [], []
    all_model_labels, all_model_preds = [], []
    all_method_labels, all_method_preds = [], []

    for batch in loader:
        # 移动到设备
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        extra_features = batch["extra_features"].to(device)
        labels = batch["labels"].to(device)
        model_labels = batch["model_labels"].to(device)
        method_labels = batch["method_labels"].to(device)

        # 前向
        outputs = model(input_ids, attention_mask, extra_features)
        targets = {
            "labels": labels,
            "model_labels": model_labels,
            "method_labels": method_labels,
        }
        loss_dict = criterion(outputs, targets)
        total_loss += loss_dict["total"].item()

        # 主任务
        preds = torch.argmax(outputs["label_logits"], dim=-1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

        # 模型家族子任务 (仅 label=1)
        model_preds = torch.argmax(outputs["model_logits"], dim=-1)
        for i in range(len(labels)):
            if labels[i].item() == 1 and model_labels[i].item() != IGNORE_INDEX:
                all_model_preds.append(model_preds[i].item())
                all_model_labels.append(model_labels[i].item())

        # 人机协作子任务 (仅 label=2)
        method_preds = torch.argmax(outputs["method_logits"], dim=-1)
        for i in range(len(labels)):
            if labels[i].item() == 2 and method_labels[i].item() != IGNORE_INDEX:
                all_method_preds.append(method_preds[i].item())
                all_method_labels.append(method_labels[i].item())

    # ── 指标计算 ──
    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="weighted")
    model_acc = accuracy_score(all_model_labels, all_model_preds) if all_model_labels else 0.0
    method_acc = accuracy_score(all_method_labels, all_method_preds) if all_method_labels else 0.0

    report_str = classification_report(
        all_labels, all_preds,
        target_names=["human(0)", "ai(1)", "mixed(2)"],
        digits=4,
        zero_division=0,
    )

    result = {
        f"{prefix}_loss": total_loss / max(1, len(loader)),
        f"{prefix}_accuracy": accuracy,
        f"{prefix}_f1": f1,
        f"{prefix}_model_accuracy": model_acc,
        f"{prefix}_method_accuracy": method_acc,
        f"{prefix}_classification_report": report_str,
    }

    # 打印摘要
    print(
        f"  [{prefix}] loss={result[f'{prefix}_loss']:.4f}  "
        f"acc={accuracy:.4f}  f1={f1:.4f}  "
        f"model_acc={model_acc:.4f}  method_acc={method_acc:.4f}"
    )

    return result


# ──────────────────────────────────────────────
# Checkpoint 工具
# ──────────────────────────────────────────────


def save_training_checkpoint(
    path: str,
    epoch: int,
    global_step: int,
    model: nn.Module,
    optimizer: AdamW,
    scheduler,
    val_results: Dict,
    normalizer: FeatureNormalizer,
    extractor: FeatureExtractor,
    train_indices: List[int],
    val_indices: List[int],
    best_f1: float,
    best_epoch: int,
    args: argparse.Namespace,
):
    """保存完整训练状态, 便于断点续训与推理复用."""
    torch.save(
        {
            "epoch": epoch,
            "global_step": global_step,
            "best_f1": best_f1,
            "best_epoch": best_epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "val_results": val_results,
            "feature_mean": normalizer.mean,
            "feature_std": normalizer.std,
            "fingerprint_feature_names": list(FeatureExtractor.FEATURE_NAMES),
            "fingerprint_metadata": extractor.get_cache_metadata(),
            "train_indices": train_indices,
            "val_indices": val_indices,
            "args": args,
        },
        path,
    )


def load_resume_checkpoint(
    resume_path: Optional[str],
    device: torch.device,
) -> Optional[Dict]:
    """按需加载断点 checkpoint."""
    if not resume_path:
        return None
    if not os.path.exists(resume_path):
        raise FileNotFoundError(f"未找到 resume checkpoint: {resume_path}")
    print(f"[恢复] 加载 checkpoint: {resume_path}")
    checkpoint = torch.load(
        resume_path,
        map_location=device,
        weights_only=False,
    )
    print(
        f"  [恢复] epoch={checkpoint.get('epoch', 'N/A')}  "
        f"global_step={checkpoint.get('global_step', 'N/A')}"
    )
    return checkpoint


# ──────────────────────────────────────────────
# 训练主循环
# ──────────────────────────────────────────────


def train(args: argparse.Namespace):
    # ── 初始化 ──
    set_seed(args.seed)
    device = get_device()
    print(f"[设备] {device}")
    print(f"[配置] {args}")
    resume_checkpoint = load_resume_checkpoint(args.resume_from, device)

    # ── Tokenizer ──
    print("[加载] tokenizer ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_token_id = tokenizer.pad_token_id or 0

    # ── 加载文本并提取特征 ──
    print("[加载] 训练数据 ...")
    train_texts = load_jsonl_texts(args.train_path)
    train_labels_full = load_jsonl_labels(args.train_path)
    print(f"  共 {len(train_texts)} 条文本")

    # 特征提取 + 缓存
    print("[特征] 提取 & 标准化 ...")
    raw_features, normalizer, extractor = get_or_compute_features(
        train_texts,
        cache_path=args.feature_cache,
        device=device,
        force_recompute=args.recompute_features,
    )

    # ── 划分 train/val ──
    n = len(train_texts)
    val_size = max(1, int(n * args.val_ratio))
    if val_size >= n:
        raise ValueError(
            f"val_size={val_size} 必须小于样本总数 {n}。请减小 --val_ratio。"
        )

    if resume_checkpoint and "train_indices" in resume_checkpoint and "val_indices" in resume_checkpoint:
        train_indices = list(resume_checkpoint["train_indices"])
        val_indices = list(resume_checkpoint["val_indices"])
        print(f"[划分] 从 checkpoint 恢复 train/val 划分: train={len(train_indices)}  val={len(val_indices)}")
    else:
        splitter = StratifiedShuffleSplit(
            n_splits=1,
            test_size=val_size,
            random_state=args.seed,
        )
        all_indices = np.arange(n)
        train_idx_arr, val_idx_arr = next(splitter.split(all_indices, train_labels_full))
        train_indices = train_idx_arr.tolist()
        val_indices = val_idx_arr.tolist()
        print(f"[划分] train={len(train_indices)}  val={val_size}")

    # 在训练集上 fit normalizer / 或从 checkpoint 恢复
    train_raw = raw_features[train_indices]
    if resume_checkpoint and "feature_mean" in resume_checkpoint and "feature_std" in resume_checkpoint:
        normalizer.mean = resume_checkpoint["feature_mean"]
        normalizer.std = resume_checkpoint["feature_std"]
        print("[归一化] 从 checkpoint 恢复 normalizer 参数")
    else:
        normalizer.fit(train_raw)
    all_features = normalizer.transform(raw_features)  # 全部变换

    # ── 创建 Dataset / DataLoader ──
    print("[数据] 创建 Dataset ...")
    full_dataset = AIGCDataset(
        jsonl_path=args.train_path,
        tokenizer=tokenizer,
        max_len=args.max_len,
        extra_features=all_features,
        mode="train",
    )

    train_dataset = Subset(full_dataset, train_indices)
    val_dataset = Subset(full_dataset, val_indices)

    collator = AIGCDataCollator(pad_token_id=pad_token_id)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size * 2,
        shuffle=False,
        collate_fn=collator,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    print(f"  train batches: {len(train_loader)}  val batches: {len(val_loader)}")

    # ── 模型 ──
    print("[模型] 初始化 AIContentDetector ...")
    model = AIContentDetector(
        model_name=args.model_name,
        hidden_size=768,
        fingerprint_dim=len(FeatureExtractor.FEATURE_NAMES),
        stat_feature_dim=len(FeatureExtractor.STAT_FEATURE_NAMES),
        attribution_feature_dim=len(FeatureExtractor.ATTRIBUTION_FEATURE_NAMES),
        num_labels=3,
        num_families=8,
        num_methods=4,
    )
    model.to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  参数量: {total_params:,}  (可训练: {trainable_params:,})")

    # ── 损失函数 ──
    criterion = AIGCLoss(
        label_weights=args.label_weights,
        lambda_model=args.lambda_model,
        lambda_attribution=args.lambda_attribution,
        lambda_method=args.lambda_method,
        lambda_contrast=args.lambda_contrast,
        lambda_fingerprint_contrast=args.lambda_fingerprint_contrast,
        supcon_temperature=args.supcon_temperature,
    ).to(device)

    # ── 优化器 & 调度器 ──
    optimizer = AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        eps=1e-8,
    )

    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    print(f"[优化] lr={args.lr}  warmup={warmup_steps}  total_steps={total_steps}")

    # ── Checkpoint 目录 ──
    os.makedirs(args.output_dir, exist_ok=True)

    # ── 训练循环 ──
    best_f1 = 0.0
    best_epoch = -1
    global_step = 0
    start_epoch = 1

    if resume_checkpoint is not None:
        model.load_state_dict(resume_checkpoint["model_state_dict"])
        if "optimizer_state_dict" in resume_checkpoint:
            optimizer.load_state_dict(resume_checkpoint["optimizer_state_dict"])
        if "scheduler_state_dict" in resume_checkpoint:
            scheduler.load_state_dict(resume_checkpoint["scheduler_state_dict"])
        global_step = resume_checkpoint.get("global_step", 0)
        best_f1 = resume_checkpoint.get(
            "best_f1",
            resume_checkpoint.get("val_results", {}).get("val_f1", 0.0),
        )
        best_epoch = resume_checkpoint.get(
            "best_epoch",
            resume_checkpoint.get("epoch", -1),
        )
        start_epoch = resume_checkpoint.get("epoch", 0) + 1
        print(
            f"[恢复] 将从 epoch {start_epoch} 继续, "
            f"当前 best_f1={best_f1:.4f} (epoch={best_epoch})"
        )

    print("\n" + "=" * 60)
    print("开始训练")
    print("=" * 60)

    if start_epoch > args.epochs:
        print(
            f"[恢复] checkpoint 已训练到 epoch {start_epoch - 1}, "
            f"不小于当前 --epochs={args.epochs}，将跳过训练阶段。"
        )

    for epoch in range(start_epoch, args.epochs + 1):
        print(f"\n─── Epoch {epoch}/{args.epochs} ───")
        epoch_start = time.time()

        # ── Train ──
        model.train()
        train_loss = 0.0
        train_preds, train_labels = [], []

        for step, batch in enumerate(train_loader):
            # 移动到设备
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            extra_features = batch["extra_features"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            model_labels = batch["model_labels"].to(device, non_blocking=True)
            method_labels = batch["method_labels"].to(device, non_blocking=True)

            # 前向
            outputs = model(input_ids, attention_mask, extra_features)
            targets = {
                "labels": labels,
                "model_labels": model_labels,
                "method_labels": method_labels,
            }
            loss_dict = criterion(outputs, targets)
            loss = loss_dict["total"]

            # 反向
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            scheduler.step()

            train_loss += loss.item()
            preds = torch.argmax(outputs["label_logits"], dim=-1)
            train_preds.extend(preds.cpu().numpy())
            train_labels.extend(labels.cpu().numpy())

            global_step += 1

            # 日志
            if (step + 1) % args.log_every == 0:
                lr_now = scheduler.get_last_lr()[0]
                print(
                    f"  step {step+1:4d}/{len(train_loader)}  "
                    f"loss={loss.item():.4f}  lr={lr_now:.2e}"
                )

        # Epoch 训练指标
        train_acc = accuracy_score(train_labels, train_preds)
        avg_train_loss = train_loss / len(train_loader)

        # ── Validation ──
        val_results = evaluate(model, val_loader, criterion, device, prefix="val")

        epoch_time = time.time() - epoch_start
        print(f"  ⏱ {epoch_time:.1f}s  train_loss={avg_train_loss:.4f}  train_acc={train_acc:.4f}")

        # ── Checkpoint ──
        val_f1 = val_results["val_f1"]
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch
            checkpoint_path = os.path.join(args.output_dir, "best_model.pt")
            save_training_checkpoint(
                path=checkpoint_path,
                epoch=epoch,
                global_step=global_step,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                val_results=val_results,
                normalizer=normalizer,
                extractor=extractor,
                train_indices=train_indices,
                val_indices=val_indices,
                best_f1=best_f1,
                best_epoch=best_epoch,
                args=args,
            )
            print(f"  ✅ 新最佳模型! F1={val_f1:.4f}  已保存至 {checkpoint_path}")

        latest_path = os.path.join(args.output_dir, "last_checkpoint.pt")
        save_training_checkpoint(
            path=latest_path,
            epoch=epoch,
            global_step=global_step,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            val_results=val_results,
            normalizer=normalizer,
            extractor=extractor,
            train_indices=train_indices,
            val_indices=val_indices,
            best_f1=best_f1,
            best_epoch=best_epoch,
            args=args,
        )
        print(f"  💾 已更新断点: {latest_path}")

        # 定期保存
        if epoch % args.save_every == 0:
            periodic_path = os.path.join(args.output_dir, f"checkpoint_epoch{epoch}.pt")
            save_training_checkpoint(
                path=periodic_path,
                epoch=epoch,
                global_step=global_step,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                val_results=val_results,
                normalizer=normalizer,
                extractor=extractor,
                train_indices=train_indices,
                val_indices=val_indices,
                best_f1=best_f1,
                best_epoch=best_epoch,
                args=args,
            )
            print(f"  💾 定期保存: {periodic_path}")

    # ── 训练完成 ──
    print("\n" + "=" * 60)
    print(f"训练完成! 最佳 epoch={best_epoch}, 最佳 val_f1={best_f1:.4f}")
    print("=" * 60)

    # ── 最终评估: 加载最佳模型跑测试集 ──
    if os.path.exists(os.path.join(args.output_dir, "best_model.pt")):
        print("\n[最终评估] 加载最佳模型 ...")
        checkpoint = torch.load(
            os.path.join(args.output_dir, "best_model.pt"),
            map_location=device,
            weights_only=False,
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        final_val = evaluate(model, val_loader, criterion, device, prefix="final")
        print("\n分类报告:")
        print(final_val.get("final_classification_report", "N/A"))

    # 保存 normalizer 以便推理时使用
    norm_path = os.path.join(args.output_dir, "normalizer.npz")
    np.savez(norm_path, mean=normalizer.mean, std=normalizer.std)
    print(f"[归一化参数] 已保存至 {norm_path}")

    print("\nDone!")


# ──────────────────────────────────────────────
# 入口
# ──────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AIGC 文本检测模型训练")

    # 数据
    parser.add_argument("--train_path", type=str, required=True, help="训练集 JSONL 路径")
    parser.add_argument("--output_dir", type=str, default="./output", help="输出目录")
    parser.add_argument("--feature_cache", type=str, default=None, help="特征缓存 .npy 路径")
    parser.add_argument("--recompute_features", action="store_true", help="强制重新计算特征")
    parser.add_argument("--resume_from", type=str, default=None, help="断点续训 checkpoint 路径")

    # 模型
    parser.add_argument("--model_name", type=str, default="distilbert-base-uncased", help="预训练模型名称")
    parser.add_argument("--max_len", type=int, default=512, help="最大序列长度")

    # 训练
    parser.add_argument("--epochs", type=int, default=10, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=16, help="批次大小")
    parser.add_argument("--lr", type=float, default=2e-5, help="学习率")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="权重衰减")
    parser.add_argument("--warmup_ratio", type=float, default=0.1, help="warmup 比例")
    parser.add_argument("--max_grad_norm", type=float, default=1.0, help="梯度裁剪上限")
    parser.add_argument("--val_ratio", type=float, default=0.1, help="验证集比例")

    # 损失
    parser.add_argument("--label_weights", type=float, nargs=3, default=[1.0, 2.0, 1.5],
                        help="主分类权重 [human, ai, mixed]")
    parser.add_argument("--lambda_model", type=float, default=0.5, help="模型家族子任务损失权重")
    parser.add_argument("--lambda_attribution", type=float, default=0.2, help="fingerprint 归因辅助损失权重")
    parser.add_argument("--lambda_method", type=float, default=0.1, help="人机协作子任务损失权重")
    parser.add_argument("--lambda_contrast", type=float, default=0.3, help="监督对比损失权重")
    parser.add_argument("--lambda_fingerprint_contrast", type=float, default=0.2,
                        help="fingerprint 分支监督对比损失权重")
    parser.add_argument("--supcon_temperature", type=float, default=0.07, help="SupCon 温度系数")

    # 其他
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader workers")
    parser.add_argument("--log_every", type=int, default=50, help="日志打印间隔 (steps)")
    parser.add_argument("--save_every", type=int, default=5, help="定期保存间隔 (epochs)")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
