"""
model.py — AIContentDetector 核心模型

架构总览（数据流）:

原始文本
    ├──→ FeatureExtractor.extract_all() → 13维 Fingerprint 特征
    ├──→ AutoTokenizer → input_ids + attention_mask
    └──→ AIContentDetector.forward()
            ├── DistilBERT → [CLS] + token序列
            ├── Multi-Scale CNN → 局部特征 (3/5/7 三尺度)
            ├── Fingerprint Projection → Fingerprint Embedding
            ├── Cross-Attention → Fingerprint × 语义融合
            ├── Concat → FC分类头 → label (0/1/2)
            ├── label=1时: model_head → family (0-7)
            ├── fingerprint_head → family (0-7)
            └── label=2时: method_head → method (0-3)

创新点:
    #1 Multi-Scale CNN          — 多尺度局部特征提取
    #2 Cross-Attention Fusion   — 手工-语义交叉注意力融合
    #3 Learnable Feature Gate   — 可学习特征贡献门控
    #17 Class-Weighted Loss      — 类别加权损失 (假阴性更高权重)
    #18 Supervised Contrastive  — 监督对比学习 (label=1时同family拉近, 不同family推远)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Optional, Tuple
from transformers import AutoModel


# ═══════════════════════════════════════════════
# 新增: Model Fingerprint 模块
# ═══════════════════════════════════════════════


class ModelFingerprint(nn.Module):
    """
    Lightweight LLMDet 风格的 Model Fingerprint 模块。

    输入:
        fingerprint_features: (B, 13)

    输出:
        fingerprint_embedding: (B, H)
    """

    def __init__(self, fingerprint_dim: int = 13, hidden_size: int = 768):
        super().__init__()
        self.feature_gate = nn.Parameter(torch.ones(fingerprint_dim))
        self.projection = nn.Sequential(
            nn.Linear(fingerprint_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, hidden_size),
            nn.LayerNorm(hidden_size),
        )

    def forward(self, fingerprint_features: torch.Tensor) -> torch.Tensor:
        gated_features = fingerprint_features * self.feature_gate
        return self.projection(gated_features)


# ═══════════════════════════════════════════════
# 创新点一: Multi-Scale CNN
# ═══════════════════════════════════════════════


class MultiScaleCNN(nn.Module):
    """
    多尺度局部特征提取模块。

    在 BERT token 序列上并行叠加三组 1D 卷积：
        kernel=3 —— 短距离 n-gram (词汇搭配习惯)
        kernel=5 —— 中距离 n-gram (短语结构)
        kernel=7 —— 长距离 n-gram (句式模式)
    每路接 AdaptiveMaxPool1d → 256-dim → concat → FC → LayerNorm。

    Input:  (batch, seq_len, hidden_size)     ← BERT last_hidden
    Output: (batch, hidden_size)               ← 多尺度融合局部特征
    """

    def __init__(self, hidden_size: int = 768, cnn_channels: int = 256):
        super().__init__()
        self.convs = nn.ModuleDict({
            "kernel_3": nn.Sequential(
                nn.Conv1d(hidden_size, cnn_channels, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.AdaptiveMaxPool1d(1),
            ),
            "kernel_5": nn.Sequential(
                nn.Conv1d(hidden_size, cnn_channels, kernel_size=5, padding=2),
                nn.ReLU(),
                nn.AdaptiveMaxPool1d(1),
            ),
            "kernel_7": nn.Sequential(
                nn.Conv1d(hidden_size, cnn_channels, kernel_size=7, padding=3),
                nn.ReLU(),
                nn.AdaptiveMaxPool1d(1),
            ),
        })
        self.fc = nn.Linear(cnn_channels * 3, hidden_size)
        self.layer_norm = nn.LayerNorm(hidden_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Args:
            hidden_states: (batch, seq_len, hidden_size)
        Returns:
            (batch, hidden_size)
        """
        # Conv1D 要求 (batch, channels, seq_len)
        x = hidden_states.transpose(1, 2)  # (B, H, S)

        outputs = []
        for conv in self.convs.values():
            out = conv(x)               # (B, C, 1)
            outputs.append(out.squeeze(-1))  # (B, C)

        concat = torch.cat(outputs, dim=-1)  # (B, C*3)
        return self.layer_norm(self.fc(concat))  # (B, H)


# ═══════════════════════════════════════════════
# 创新点二: Cross-Attention 特征融合
# ═══════════════════════════════════════════════


class CrossAttentionFusion(nn.Module):
    """
    交叉注意力特征融合模块（创新点二）。

    以 Fingerprint Embedding 为 Query, BERT 完整 token 序列为 Key/Value，
    让模型指纹从序列不同位置提取最相关的语义信息。

    Input:
        fingerprint_embedding (batch, H) — Fingerprint Projection 输出
        hidden_states  (batch, S, H) — BERT 完整 token 序列
        key_padding_mask (batch, S)  — attention mask (1=有效, 0=padding)

    Output:
        fused_features (batch, H)    — 深度融合后向量
    """

    def __init__(self, hidden_size: int = 768, num_heads: int = 8):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_heads,
            batch_first=True,
            dropout=0.1,
        )
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(0.1)

    def forward(
        self,
        fingerprint_embedding: torch.Tensor,   # (B, H)
        hidden_states: torch.Tensor,           # (B, S, H)  ← 完整 token 序列
        attention_mask: Optional[torch.Tensor] = None,  # (B, S)  1=有效, 0=padding
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Returns:
            fused: (B, H)
            attn_weights: 当前返回 None (need_weights=False)
        """
        query = fingerprint_embedding.unsqueeze(1)  # (B, 1, H)

        # K / V = 完整 token 序列 (B, S, H)
        # 这样手工特征能从序列不同位置选择性地提取语义
        # (attention_mask: 1=有效 → 转为 key_padding_mask: True=padding)
        pad_mask = (
            ~attention_mask.bool() if attention_mask is not None else None
        )
        attn_output, attn_weights = self.cross_attn(
            query=query,
            key=hidden_states,
            value=hidden_states,
            key_padding_mask=pad_mask,
            need_weights=False,
        )
        # attn_output: (B, 1, H)

        fused = self.dropout(attn_output.squeeze(1))  # (B, H)
        fused = self.layer_norm(fused)
        return fused, None


# ═══════════════════════════════════════════════
# 主模型: AIContentDetector
# ═══════════════════════════════════════════════


class AIContentDetector(nn.Module):
    """
    AIGC 文本检测主模型。

    多任务架构:
        - label_head:  3 类主分类 (0=人类, 1=纯AI, 2=人机混合)
        - model_head:  8 类模型家族分类 (family 0-7, 仅 label=1 时有效)
        - method_head: 4 类人机协作模式分类 (仅 label=2 时有效)
    """

    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        hidden_size: int = 768,
        fingerprint_dim: int = 13,
        stat_feature_dim: int = 9,
        attribution_feature_dim: int = 4,
        num_labels: int = 3,
        num_families: int = 8,
        num_methods: int = 4,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.fingerprint_dim = fingerprint_dim
        self.stat_feature_dim = stat_feature_dim
        self.attribution_feature_dim = attribution_feature_dim

        # ── BERT 骨干网络 ──
        self.bert = AutoModel.from_pretrained(model_name)

        # ── 新增: Model Fingerprint 模块 ──
        self.model_fingerprint = ModelFingerprint(fingerprint_dim, hidden_size)

        # ── 创新点一: 多尺度 CNN ──
        self.multi_scale_cnn = MultiScaleCNN(hidden_size, cnn_channels=256)

        # ── 创新点二: 交叉注意力融合 ──
        self.cross_attention = CrossAttentionFusion(hidden_size, num_heads=8)

        # ── 分类头 ──
        # 融合特征 (768) + CNN 特征 (768) = 1536
        combined_dim = hidden_size * 2

        self.classifier = nn.Sequential(
            nn.Linear(combined_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_labels),
        )

        # 模型家族分类头: 8 类 (family 0-7)
        self.model_classifier = nn.Sequential(
            nn.Linear(combined_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_families),
        )

        # 显式 attribution 辅助头: 仅使用 fingerprint_embedding 预测 family
        self.attribution_classifier = nn.Sequential(
            nn.Linear(hidden_size, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_families),
        )

        # 人机协作模式分类头: 4 类 (method 0-3)
        self.method_classifier = nn.Sequential(
            nn.Linear(combined_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_methods),
        )

        # ── 创新点五: 对比学习投影头 ──
        # 将 combined 向量投影到对比空间，用于 SupCon Loss
        # label=1 时同 family 拉近、不同 family 推远
        self.contrast_proj = nn.Sequential(
            nn.Linear(combined_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 128),
        )

        # fingerprint 分支的第二路对比学习投影头
        # 直接约束 attribution 指纹空间的 family 结构
        self.fingerprint_contrast_proj = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
        )

        self._init_weights()

    def _init_weights(self):
        """使用 xavier 初始化线性层权重."""
        for module in [
            self.model_fingerprint,
            self.classifier,
            self.model_classifier,
            self.attribution_classifier,
            self.method_classifier,
            self.contrast_proj,
            self.fingerprint_contrast_proj,
        ]:
            for layer in module.modules():
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        extra_features: torch.Tensor,
        return_embeddings: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            input_ids:      (batch, seq_len)
            attention_mask: (batch, seq_len)
            extra_features: (batch, 13)  经过标准化后的 fingerprint 特征
            return_embeddings: 是否返回中间嵌入向量 (用于分析/可视化)

        Returns:
            dict with keys:
                - label_logits:      (batch, 3)  主分类 logits
                - model_logits:      (batch, 8)  模型家族 logits
                - attribution_model_logits: (batch, 8) fingerprint 辅助 family logits
                - method_logits:     (batch, 4)  人机协作模式 logits
                - contrast_embeddings: (batch, 128) 对比学习嵌入 (SupCon)
                - fingerprint_contrast_embeddings: (batch, 128) 指纹分支对比学习嵌入
                - feature_weights:   (13,)       门控权重 (detached)
                - fingerprint_embedding: (batch, H) 指纹嵌入
                - embeddings (可选): (batch, combined_dim)  拼接后的嵌入向量
        """
        # ── Step 1: BERT 编码 ──
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        last_hidden = outputs.last_hidden_state   # (B, S, H)

        # ── Step 2: Multi-Scale CNN 局部特征 ──
        cnn_features = self.multi_scale_cnn(last_hidden)  # (B, H)

        # ── Step 3: Model Fingerprint 编码 ──
        fingerprint_embedding = self.model_fingerprint(extra_features)  # (B, H)

        # ── Step 4: Cross-Attention 融合 ──
        # Q=Fingerprint Embedding, K=V=完整token序列
        fused_features, _ = self.cross_attention(
            fingerprint_embedding, last_hidden, attention_mask
        )  # (B, H)

        # ── Step 5: 拼接 → 分类头 ──
        combined = torch.cat([fused_features, cnn_features], dim=-1)  # (B, H*2)

        # ── Step 6: 对比学习投影 ──
        contrast_emb = self.contrast_proj(combined)       # (B, 128)
        fingerprint_contrast_emb = self.fingerprint_contrast_proj(fingerprint_embedding)  # (B, 128)

        # ── Step 7: 显式 attribution 辅助头 ──
        attribution_model_logits = self.attribution_classifier(fingerprint_embedding)  # (B, 8)

        # ── Step 8: 多任务输出 ──
        label_logits = self.classifier(combined)          # (B, 3)
        model_logits = self.model_classifier(combined)    # (B, 8)
        method_logits = self.method_classifier(combined)  # (B, 4)

        result = {
            "label_logits": label_logits,
            "model_logits": model_logits,
            "attribution_model_logits": attribution_model_logits,
            "method_logits": method_logits,
            "contrast_embeddings": contrast_emb,          # for SupCon loss
            "fingerprint_contrast_embeddings": fingerprint_contrast_emb,
            "feature_weights": self.model_fingerprint.feature_gate.detach().cpu(),
            "fingerprint_embedding": fingerprint_embedding.detach(),
        }

        if return_embeddings:
            result["embeddings"] = combined.detach()

        return result

    # ── 可解释性接口 ──

    def get_feature_importance(self) -> np.ndarray:
        """
        返回各手工特征的重要性权重 (创新点三).

        Returns:
            np.ndarray, shape (13,), 对应 13 个 fingerprint 特征的权重.
        """
        return self.model_fingerprint.feature_gate.detach().cpu().numpy()

    def predict(self, input_ids, attention_mask, extra_features):
        """
        推理接口: 返回最终预测结果.

        Returns:
            dict with keys:
                - label_pred: (batch,)  0/1/2
                - model_pred: (batch,)  0-7 (仅在 label=1 时有效)
                - method_pred: (batch,) 0-3 (仅在 label=2 时有效)
        """
        with torch.no_grad():
            outputs = self.forward(input_ids, attention_mask, extra_features)

        label_logits = outputs["label_logits"]
        label_pred = torch.argmax(label_logits, dim=-1)

        model_logits = outputs["model_logits"]
        model_pred = torch.argmax(model_logits, dim=-1)

        method_logits = outputs["method_logits"]
        method_pred = torch.argmax(method_logits, dim=-1)

        return {
            "label_pred": label_pred,
            "model_pred": model_pred,
            "method_pred": method_pred,
        }


# ═══════════════════════════════════════════════
# 创新点五: 监督对比学习损失 (Supervised Contrastive)
# ═══════════════════════════════════════════════


class SupConLoss(nn.Module):
    """
    监督对比学习损失。

    仅针对 label=1 (纯AI) 样本，利用 family 标签:
        - 同 family 的样本在对比空间中拉近
        - 不同 family 的样本在对比空间中推远

    不参与对比的样本 (label≠1) 不贡献梯度。

    数学 (Khosla et al., 2020):
        L_i = -1/|P(i)| Σ_{p∈P(i)} log( exp(sim(z_i,z_p)/τ) / Σ_{a≠i} exp(sim(z_i,z_a)/τ) )

    where P(i) = {同 family 的其他样本}, τ = temperature
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        embeddings: torch.Tensor,       # (B, D) 对比嵌入
        labels: torch.Tensor,           # (B,)  主标签
        family_labels: torch.Tensor,    # (B,)  family 标签 (-100 = 忽略)
    ) -> torch.Tensor:
        """
        计算监督对比损失。

        仅对 label=1 且 family_labels ≠ -100 的样本计算。
        如果 batch 中符合条件的样本 < 2 个，返回 0。
        """
        # ── 筛选 label=1 的样本 ──
        ai_mask = (labels == 1) & (family_labels != -100)
        n_ai = ai_mask.sum().item()

        if n_ai < 2:
            return torch.tensor(0.0, device=embeddings.device, requires_grad=True)

        feats = embeddings[ai_mask]          # (M, D)
        families = family_labels[ai_mask]    # (M,)

        # L2 normalize
        feats = F.normalize(feats, dim=-1)

        # 相似度矩阵
        sim = feats @ feats.T / self.temperature   # (M, M)

        # 正样本 mask: 同 family 且非自身
        pos_mask = (families.unsqueeze(0) == families.unsqueeze(1))  # (M, M)
        pos_mask.fill_diagonal_(False)

        # 分母: exp(sim) 对所有 j≠i 求和
        exp_sim = torch.exp(sim)
        denom = exp_sim.sum(dim=1) - exp_sim.diagonal()  # (M,)

        # 逐个 anchor 计算
        losses = []
        for i in range(n_ai):
            pos_idx = pos_mask[i].nonzero(as_tuple=True)[0]
            if len(pos_idx) == 0:
                continue
            pos_sum = exp_sim[i, pos_idx].sum()
            losses.append(-torch.log(pos_sum / denom[i].clamp(min=1e-8)))

        if not losses:
            return torch.tensor(0.0, device=embeddings.device, requires_grad=True)

        return torch.stack(losses).mean()


# ═══════════════════════════════════════════════
# 创新点六: 类别加权损失
# ═══════════════════════════════════════════════


class AIGCLoss(nn.Module):
    """
    多任务组合损失.

    六个损失分量:
        1. ℒ_label      — 主分类损失 (加权交叉熵)
        2. ℒ_model      — 模型家族分类损失 (仅在 label=1 时计算, ignore_index=-100)
        3. ℒ_attr       — fingerprint 显式归因辅助损失 (仅在 label=1 时计算)
        4. ℒ_method     — 人机协作模式分类损失 (仅在 label=2 时计算, ignore_index=-100)
        5. ℒ_contrast   — 融合表征上的监督对比损失
        6. ℒ_fp_contrast — fingerprint 表征上的监督对比损失

    ℒ_total = ℒ_label
            + λ_model·ℒ_model
            + λ_attr·ℒ_attr
            + λ_method·ℒ_method
            + λ_contrast·ℒ_contrast
            + λ_fp_contrast·ℒ_fp_contrast

    权重设计:
        - 人类(AI, 混合) = [1.0, 2.0, 1.5]
          → 更高的 AI 权重减少假阴性 (漏检 AI 文本)
        - λ_model=0.5 λ_method=0.1 λ_contrast=0.3
    """

    def __init__(
        self,
        label_weights: Optional[list] = None,
        lambda_model: float = 0.3,
        lambda_attribution: float = 0.2,
        lambda_method: float = 0.3,
        lambda_contrast: float = 0.3,
        lambda_fingerprint_contrast: float = 0.2,
        supcon_temperature: float = 0.07,
    ):
        super().__init__()
        if label_weights is None:
            label_weights = [1.0, 2.0, 1.5]  # [人类, AI, 混合]
        self.label_ce = nn.CrossEntropyLoss(
            weight=torch.tensor(label_weights),
        )
        self.model_ce = nn.CrossEntropyLoss(ignore_index=-100)
        self.attribution_ce = nn.CrossEntropyLoss(ignore_index=-100)
        self.method_ce = nn.CrossEntropyLoss(ignore_index=-100)
        self.contrastive = SupConLoss(temperature=supcon_temperature)
        self.lambda_model = lambda_model
        self.lambda_attribution = lambda_attribution
        self.lambda_method = lambda_method
        self.lambda_contrast = lambda_contrast
        self.lambda_fingerprint_contrast = lambda_fingerprint_contrast

    @staticmethod
    def _zero_loss_like(reference: torch.Tensor) -> torch.Tensor:
        """返回与 reference 保持设备/图连接的 0 loss."""
        return reference.sum() * 0.0

    def _safe_task_loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        criterion: nn.CrossEntropyLoss,
    ) -> torch.Tensor:
        """当一个 batch 中没有有效标签时, 避免 CrossEntropyLoss 返回 nan."""
        valid_mask = targets != -100
        if not valid_mask.any():
            return self._zero_loss_like(logits)
        return criterion(logits, targets)

    def forward(
        self,
        preds: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            preds:   模型输出, 含 label_logits/model_logits/method_logits/contrast_embeddings
            targets: 目标, 含 labels/model_labels/method_labels

        Returns:
            dict with keys:
                total, label_loss, model_loss, attribution_loss, method_loss,
                contrast_loss, fingerprint_contrast_loss
        """
        label_loss = self.label_ce(preds["label_logits"], targets["labels"])
        model_loss = self._safe_task_loss(
            preds["model_logits"],
            targets["model_labels"],
            self.model_ce,
        )
        attribution_loss = self._safe_task_loss(
            preds["attribution_model_logits"],
            targets["model_labels"],
            self.attribution_ce,
        )
        method_loss = self._safe_task_loss(
            preds["method_logits"],
            targets["method_labels"],
            self.method_ce,
        )

        # 监督对比损失 (仅 label=1 参与)
        contrast_loss = self.contrastive(
            preds["contrast_embeddings"],
            targets["labels"],
            targets["model_labels"],
        )
        fingerprint_contrast_loss = self.contrastive(
            preds["fingerprint_contrast_embeddings"],
            targets["labels"],
            targets["model_labels"],
        )

        total = (
            label_loss
            + self.lambda_model * model_loss
            + self.lambda_attribution * attribution_loss
            + self.lambda_method * method_loss
            + self.lambda_contrast * contrast_loss
            + self.lambda_fingerprint_contrast * fingerprint_contrast_loss
        )

        return {
            "total": total,
            "label_loss": label_loss,
            "model_loss": model_loss,
            "attribution_loss": attribution_loss,
            "method_loss": method_loss,
            "contrast_loss": contrast_loss,
            "fingerprint_contrast_loss": fingerprint_contrast_loss,
        }
