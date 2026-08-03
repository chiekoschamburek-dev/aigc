"""
inference.py — AIGC 文本检测推理与提交文件生成

流程:
    1. 加载训练好的模型 checkpoint (含 normalizer 参数)
    2. 加载测试集 (test_a_release.jsonl)
    3. 提取 + 标准化 13 维 Fingerprint 特征
    4. 逐 batch 推理
    5. 生成提交 JSONL 文件

输出格式:
    {"id": xx, "label": 0|1|2, "family": -1|<0-7>}
    label=0/2 → family=-1
    label=1   → family=预测的模型家族编号 (0-7)

用法:
    python inference.py --checkpoint output/best_model.pt \\
                        --test_path data/test_a_release.jsonl \\
                        --output predictions.jsonl \\
                        --batch_size 32
"""

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from dataset import AIGCDataset, AIGCDataCollator
from feature import (
    FeatureExtractor,
    FeatureNormalizer,
    load_feature_cache,
    save_feature_cache,
)
from model import AIContentDetector


# ──────────────────────────────────────────────
# 工具函数
# ──────────────────────────────────────────────


def get_device() -> torch.device:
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


def load_checkpoint(path: str, device: torch.device) -> Dict:
    """加载 checkpoint, 自动处理设备映射."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint 不存在: {path}")
    print(f"[加载] checkpoint: {path}")
    return torch.load(path, map_location=device, weights_only=False)


def load_normalizer(checkpoint: Dict, normalizer_path: Optional[str] = None) -> FeatureNormalizer:
    """
    从 checkpoint 或单独文件加载 normalizer.
    """
    normalizer = FeatureNormalizer()

    # 优先从 checkpoint 加载
    if "feature_mean" in checkpoint and "feature_std" in checkpoint:
        normalizer.mean = checkpoint["feature_mean"]
        normalizer.std = checkpoint["feature_std"]
        print("[加载] normalizer 参数来自 checkpoint")
        return normalizer

    # 尝试从单独文件加载
    if normalizer_path and os.path.exists(normalizer_path):
        data = np.load(normalizer_path)
        normalizer.mean = data["mean"]
        normalizer.std = data["std"]
        print(f"[加载] normalizer 参数来自 {normalizer_path}")
        return normalizer

    raise RuntimeError(
        "未找到 normalizer 参数。请确保 checkpoint 包含 feature_mean/feature_std, "
        "或通过 --normalizer_path 指定 .npz 文件"
    )


def get_fingerprint_metadata(checkpoint: Dict) -> Optional[Dict]:
    """从 checkpoint 中提取 fingerprint 配置元信息."""
    metadata = checkpoint.get("fingerprint_metadata")
    if metadata:
        return metadata
    feature_names = checkpoint.get("fingerprint_feature_names")
    if feature_names:
        return {"feature_names": feature_names}
    return None


# ──────────────────────────────────────────────
# 推理主函数
# ──────────────────────────────────────────────


@torch.no_grad()
def predict(args: argparse.Namespace):
    # ── 初始化 ──
    device = get_device()
    print(f"[设备] {device}")

    # ── 加载 Checkpoint ──
    checkpoint = load_checkpoint(args.checkpoint, device)
    fingerprint_metadata = get_fingerprint_metadata(checkpoint)

    # 提取训练参数
    train_args = checkpoint.get("args", None)
    model_name = getattr(train_args, "model_name", "distilbert-base-uncased")
    max_len = getattr(train_args, "max_len", 512)

    # ── Tokenizer ──
    print("[加载] tokenizer ...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_token_id = tokenizer.pad_token_id or 0

    # ── 加载 Normalizer ──
    normalizer = load_normalizer(checkpoint, args.normalizer_path)

    # ── 加载测试集文本并提取特征 ──
    print(f"[加载] 测试集: {args.test_path}")
    test_texts = load_jsonl_texts(args.test_path)
    print(f"  共 {len(test_texts)} 条")

    # 特征提取 (测试集不使用缓存, 除非指定)
    print("[特征] 提取中 ...")
    t0 = time.time()

    raw_features = None

    # 如果指定了特征缓存, 则加载并校验
    if args.feature_cache:
        raw_features, reason = load_feature_cache(
            args.feature_cache,
            texts=test_texts,
            expected_feature_dim=len(FeatureExtractor.FEATURE_NAMES),
            expected_feature_names=FeatureExtractor.FEATURE_NAMES,
            expected_metadata=fingerprint_metadata,
        )
        if raw_features is not None:
            print(f"  [缓存命中] 从 {args.feature_cache} 加载, shape={raw_features.shape}")
        elif os.path.exists(args.feature_cache):
            print(f"  [缓存失效] {args.feature_cache} ({reason}), 重新提取")

    if raw_features is None:
        extractor = FeatureExtractor(device=str(device))
        raw_features = extractor.extract_batch(test_texts, show_progress=True)
        # 如指定缓存路径则保存
        if args.feature_cache:
            save_feature_cache(
                args.feature_cache,
                raw_features,
                texts=test_texts,
                feature_names=extractor.FEATURE_NAMES,
                extra_metadata=extractor.get_cache_metadata(),
            )
            print(f"  [缓存] 特征保存至 {args.feature_cache}")

    # 标准化
    features = normalizer.transform(raw_features)
    print(f"  [完成] 耗时 {time.time() - t0:.1f}s")

    # ── 创建 Dataset / DataLoader ──
    print("[数据] 创建 DataLoader ...")
    test_dataset = AIGCDataset(
        jsonl_path=args.test_path,
        tokenizer=tokenizer,
        max_len=max_len,
        extra_features=features,
        mode="test",
    )
    collator = AIGCDataCollator(pad_token_id=pad_token_id)
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=0,
    )
    print(f"  batches: {len(test_loader)}")

    # ── 加载模型 ──
    print("[模型] 加载 AIContentDetector ...")
    model = AIContentDetector(
        model_name=model_name,
        hidden_size=768,
        fingerprint_dim=len(FeatureExtractor.FEATURE_NAMES),
        stat_feature_dim=len(FeatureExtractor.STAT_FEATURE_NAMES),
        attribution_feature_dim=len(FeatureExtractor.ATTRIBUTION_FEATURE_NAMES),
        num_labels=3,
        num_families=8,
        num_methods=4,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    val_f1 = checkpoint.get("val_results", {}).get("val_f1")
    val_f1_str = f"{val_f1:.4f}" if isinstance(val_f1, (int, float)) else "N/A"
    print(f"  epoch={checkpoint.get('epoch', '?')}  val_f1={val_f1_str}")

    # ── 推理 ──
    print("\n[推理] 开始 ...")
    results: List[Dict] = []
    t0 = time.time()

    for step, batch in enumerate(test_loader):
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        extra_features = batch["extra_features"].to(device, non_blocking=True)
        ids = batch["ids"]

        # 前向
        outputs = model(input_ids, attention_mask, extra_features)

        # 解码预测
        label_preds = torch.argmax(outputs["label_logits"], dim=-1)       # (B,)
        model_preds = torch.argmax(outputs["model_logits"], dim=-1)       # (B,)

        # 构建结果 (输出格式: id, label, family)
        for i in range(len(label_preds)):
            label = label_preds[i].item()

            # label=0/2 → family=-1; label=1 → family=预测值(0-7)
            family = model_preds[i].item() if label == 1 else -1

            results.append({
                "id": ids[i].item(),
                "label": label,
                "family": family,
            })

        # 进度
        if (step + 1) % max(1, len(test_loader) // 5) == 0:
            print(f"  [{step+1}/{len(test_loader)}] 已完成")

    elapsed = time.time() - t0
    print(f"  [完成] 共 {len(results)} 条, 耗时 {elapsed:.1f}s ({elapsed/len(results)*1000:.1f}ms/条)")

    # ── 统计分布 ──
    label_counts = {}
    for r in results:
        lbl = r["label"]
        label_counts[lbl] = label_counts.get(lbl, 0) + 1
    print(f"\n[分布] 预测标签: {dict(sorted(label_counts.items()))}")

    if label_counts.get(1, 0) > 0:
        family_dist = {}
        for r in results:
            if r["label"] == 1:
                family_dist[r["family"]] = family_dist.get(r["family"], 0) + 1
        print(f"  label=1 的 family 分布: {dict(sorted(family_dist.items()))}")

    # ── 保存提交文件 ──
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for record in results:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"\n💾 提交文件已保存至: {args.output}")


# ──────────────────────────────────────────────
# 入口
# ──────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AIGC 文本检测推理")

    parser.add_argument("--checkpoint", type=str, required=True,
                        help="模型 checkpoint 路径 (output/best_model.pt)")
    parser.add_argument("--test_path", type=str, required=True,
                        help="测试集 JSONL 路径 (test_a_release.jsonl)")
    parser.add_argument("--output", type=str, default="./predictions.jsonl",
                        help="输出提交文件路径")
    parser.add_argument("--normalizer_path", type=str, default=None,
                        help="normalizer 参数 .npz 路径 (若 checkpoint 中不包含)")
    parser.add_argument("--feature_cache", type=str, default=None,
                        help="特征缓存 .npy 路径, 加速多次推理")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="推理批次大小")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    predict(args)
