"""
dataset.py — AIGC 文本检测数据集加载模块

功能：
    1. 从 train.jsonl / test_a_release.jsonl 加载数据
    2. BERT tokenizer 编码文本
    3. 多任务标签编码：主标签(0/1/2) + 模型家族(0-7) + 人机协作模式(0-3)
    4. 动态 padding collator

标签编码说明：
    - label: 0=人类, 1=纯AI, 2=人机混合（直接使用原始值）
    - model_label: family 值 0-7（8 类, 不包含 -1）, 仅 label=1 时有效, 否则 -100(忽略)
    - method_label: 4 种 method 映射为 0-3, 仅 label=2 时有效, 否则 -100(忽略)
"""

import json
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Dict, List, Optional

# ──────────────────────────────────────────────
# 常量定义
# ──────────────────────────────────────────────

METHOD_MAP: Dict[str, int] = {
    "machine-modify-human": 0,
    "machine-continue-human (long prefix)": 1,
    "machine-continue-human (short prefix)": 2,
    "human-mix-machine": 3,
}

METHOD_NAMES: List[str] = list(METHOD_MAP.keys())

FAMILY_MIN = 0
FAMILY_MAX = 7
NUM_FAMILIES = 8   # 模型家族 8 类: 0-7

NUM_METHODS = 4    # 人机协作模式 4 类: 0-3

IGNORE_INDEX = -100  # CrossEntropyLoss ignore_index

# ──────────────────────────────────────────────
# 工具函数
# ──────────────────────────────────────────────


def load_jsonl(path: str) -> List[Dict]:
    """加载 JSONL 文件, 返回记录列表."""
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def encode_method(method_str: str) -> int:
    """将 method 字符串映射为整数标签 (0-3)."""
    if method_str not in METHOD_MAP:
        raise ValueError(f"Unknown method: '{method_str}'. Valid: {list(METHOD_MAP.keys())}")
    return METHOD_MAP[method_str]


def decode_method(method_idx: int) -> str:
    """将整数标签 (0-3) 解码回 method 字符串."""
    return METHOD_NAMES[method_idx]


def decode_family(family_idx: int) -> int:
    """将模型家族索引解码回原始 family 值 (0-7 直接映射)."""
    return family_idx


# ──────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────


class AIGCDataset(Dataset):
    """
    AIGC 文本检测数据集.

    Args:
        jsonl_path: JSONL 数据文件路径 (train 或 test).
        tokenizer: HuggingFace tokenizer 实例.
        max_len: token 序列最大长度, 默认 512.
        extra_features: 预计算的 13 维 fingerprint 特征, shape (N, 13), 默认 None.
        mode: 'train' 或 'test'.
    """

    def __init__(
        self,
        jsonl_path: str,
        tokenizer,
        max_len: int = 512,
        extra_features: Optional[np.ndarray] = None,
        mode: str = "train",
    ):
        self.data = load_jsonl(jsonl_path)
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.mode = mode
        self.extra_features = extra_features

        if extra_features is not None:
            assert len(extra_features) == len(self.data), (
                f"extra_features 长度 ({len(extra_features)}) 与数据长度 ({len(self.data)}) 不匹配"
            )

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict:
        item = self.data[idx]
        text = item["text"]

        # ── BERT tokenizer 编码 ──
        encoding = self.tokenizer(
            text,
            max_length=self.max_len,
            truncation=True,
            padding=False,
            return_tensors=None,
        )

        result = {
            "input_ids": encoding["input_ids"],
            "attention_mask": encoding["attention_mask"],
            "id": item["id"],
        }

        # ── 手工特征 (预计算传入) ──
        if self.extra_features is not None:
            result["extra_features"] = self.extra_features[idx]

        # ── 标签 (仅在训练模式下) ──
        if self.mode == "train":
            result["label"] = item["label"]

            # 模型家族标签: 仅 label=1 且 family ∈ [0, 7]
            if item["label"] == 1:
                family = item.get("family", -1)
                result["model_label"] = family if FAMILY_MIN <= family <= FAMILY_MAX else IGNORE_INDEX
            else:
                result["model_label"] = IGNORE_INDEX

            # 人机协作模式标签: 仅 label=2
            if item["label"] == 2:
                result["method_label"] = encode_method(item["method"])
            else:
                result["method_label"] = IGNORE_INDEX

        return result


# ──────────────────────────────────────────────
# Data Collator
# ──────────────────────────────────────────────


class AIGCDataCollator:
    """
    动态 padding collator.
    将 batch 内的序列 padding 到当前 batch 的最大长度, 节省显存.
    """

    def __init__(self, pad_token_id: int = 0):
        self.pad_token_id = pad_token_id

    def __call__(self, batch: List[Dict]) -> Dict:
        if not batch:
            return {}

        # ── 找到 batch 内最大序列长度 ──
        max_len = max(len(item["input_ids"]) for item in batch)

        # ── 判断是否存在某些字段 ──
        has_features = "extra_features" in batch[0] and batch[0]["extra_features"] is not None
        is_train = "label" in batch[0]

        input_ids, attention_mask, all_ids = [], [], []
        extra_features = [] if has_features else None
        labels, model_labels, method_labels = ([] if is_train else None for _ in range(3))

        for item in batch:
            seq_len = len(item["input_ids"])
            pad_len = max_len - seq_len

            input_ids.append(item["input_ids"] + [self.pad_token_id] * pad_len)
            attention_mask.append(item["attention_mask"] + [0] * pad_len)
            all_ids.append(item["id"])

            if has_features:
                extra_features.append(item["extra_features"])

            if is_train:
                labels.append(item["label"])
                model_labels.append(item.get("model_label", IGNORE_INDEX))
                method_labels.append(item.get("method_label", IGNORE_INDEX))

        result = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "ids": torch.tensor(all_ids, dtype=torch.long),
        }

        if has_features:
            result["extra_features"] = torch.tensor(
                np.array(extra_features), dtype=torch.float
            )

        if is_train:
            result["labels"] = torch.tensor(labels, dtype=torch.long)
            result["model_labels"] = torch.tensor(model_labels, dtype=torch.long)
            result["method_labels"] = torch.tensor(method_labels, dtype=torch.long)

        return result
