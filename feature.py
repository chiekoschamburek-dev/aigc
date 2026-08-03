"""
feature.py — 13 维 Fingerprint 特征提取模块

特征体系：
    统计特征 (9 维)
        1. perplexity
        2. lexical_richness
        3. sent_len_variation
        4. sent_len_variance
        5. stopword_ratio
        6. punct_density
        7. special_char_ratio
        8. fluff_ratio
        9. style_monotony

    Attribution Fingerprint (4 维)
        10. avg_nll_proxy_distilgpt2
        11. avg_nll_proxy_tiny_gpt2
        12. avg_nll_proxy_pythia_70m
        13. avg_nll_proxy_tinyllama

用法示例：
    extractor = FeatureExtractor(device="cuda")
    feats = extractor.extract_all("some text")            # shape (13,)
    feats_batch = extractor.extract_batch(list_of_texts)  # shape (N, 13)
"""

import hashlib
import json
import os
import re
import warnings
import numpy as np
import torch
from typing import Dict, List, Optional, Tuple

FEATURE_CACHE_VERSION = 2
FEATURE_CACHE_META_SUFFIX = ".meta.json"

STATISTICAL_FEATURE_NAMES = [
    "perplexity",
    "lexical_richness",
    "sent_len_variation",
    "sent_len_variance",
    "stopword_ratio",
    "punct_density",
    "special_char_ratio",
    "fluff_ratio",
    "style_monotony",
]

DEFAULT_PROXY_MODEL_SPECS = [
    ("avg_nll_proxy_distilgpt2", "distilgpt2"),
    ("avg_nll_proxy_tiny_gpt2", "sshleifer/tiny-gpt2"),
    ("avg_nll_proxy_pythia_70m", "EleutherAI/pythia-70m-deduped"),
    ("avg_nll_proxy_tinyllama", "TinyLlama/TinyLlama-1.1B-Chat-v1.0"),
]

ATTRIBUTION_FEATURE_NAMES = [name for name, _ in DEFAULT_PROXY_MODEL_SPECS]
FINGERPRINT_FEATURE_NAMES = STATISTICAL_FEATURE_NAMES + ATTRIBUTION_FEATURE_NAMES


def _hash_texts(texts: List[str]) -> str:
    """为文本序列生成稳定 hash, 用于缓存一致性校验."""
    hasher = hashlib.sha256()
    for text in texts:
        hasher.update(text.encode("utf-8"))
        hasher.update(b"\0")
    return hasher.hexdigest()


def save_feature_cache(
    cache_path: str,
    features: np.ndarray,
    texts: Optional[List[str]] = None,
    extractor_name: str = "FeatureExtractor",
    feature_names: Optional[List[str]] = None,
    extra_metadata: Optional[Dict[str, object]] = None,
) -> None:
    """保存特征缓存及其元信息."""
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    np.save(cache_path, features)

    meta = {
        "version": FEATURE_CACHE_VERSION,
        "extractor": extractor_name,
        "shape": list(features.shape),
        "dtype": str(features.dtype),
    }
    if texts is not None:
        meta["num_texts"] = len(texts)
        meta["text_sha256"] = _hash_texts(texts)
    if feature_names is not None:
        meta["feature_names"] = list(feature_names)
    if extra_metadata:
        meta.update(extra_metadata)

    with open(cache_path + FEATURE_CACHE_META_SUFFIX, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def load_feature_cache(
    cache_path: str,
    texts: Optional[List[str]] = None,
    expected_feature_dim: Optional[int] = None,
    expected_feature_names: Optional[List[str]] = None,
    expected_metadata: Optional[Dict[str, object]] = None,
) -> tuple[Optional[np.ndarray], Optional[str]]:
    """
    加载特征缓存, 并校验元信息.

    Returns:
        (features, reason)
        features 为空表示缓存无效, reason 为失效原因.
    """
    if not os.path.exists(cache_path):
        return None, "missing_cache"

    try:
        features = np.load(cache_path, allow_pickle=False)
    except Exception as exc:
        return None, f"load_failed:{exc}"

    if expected_feature_dim is not None:
        if features.ndim != 2 or features.shape[1] != expected_feature_dim:
            return None, f"feature_dim_mismatch:{features.shape}"

    meta_path = cache_path + FEATURE_CACHE_META_SUFFIX
    if not os.path.exists(meta_path):
        return None, "missing_meta"

    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    except Exception as exc:
        return None, f"meta_load_failed:{exc}"

    if meta.get("version") != FEATURE_CACHE_VERSION:
        return None, f"version_mismatch:{meta.get('version')}"

    if meta.get("shape") != list(features.shape):
        return None, f"shape_mismatch:{meta.get('shape')}!= {list(features.shape)}"

    if expected_feature_names is not None:
        cached_feature_names = meta.get("feature_names")
        if cached_feature_names != list(expected_feature_names):
            return None, "feature_names_mismatch"

    if expected_metadata is not None:
        for key, expected_value in expected_metadata.items():
            if meta.get(key) != expected_value:
                return None, f"metadata_mismatch:{key}"

    if texts is not None and meta.get("text_sha256"):
        expected_hash = _hash_texts(texts)
        if meta["text_sha256"] != expected_hash:
            return None, "text_hash_mismatch"

    return features, None

# ──────────────────────────────────────────────
# FeatureExtractor
# ──────────────────────────────────────────────


class FeatureExtractor:
    """
    13 维 fingerprint 特征提取器.

    在现有 9 维统计特征之外，额外使用多个轻量代理语言模型
    计算平均 NLL，构建 Model Attribution Fingerprint。
    """

    FEATURE_NAMES = FINGERPRINT_FEATURE_NAMES
    STAT_FEATURE_NAMES = STATISTICAL_FEATURE_NAMES
    ATTRIBUTION_FEATURE_NAMES = ATTRIBUTION_FEATURE_NAMES

    def __init__(
        self,
        device: Optional[str] = None,
        ppl_model_name: str = "distilgpt2",
        proxy_model_specs: Optional[List[Tuple[str, str]]] = None,
        max_length: int = 512,
        attribution_max_length: int = 256,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.ppl_model_name = ppl_model_name
        self.proxy_model_specs = proxy_model_specs or list(DEFAULT_PROXY_MODEL_SPECS)
        self.max_length = max_length
        self.attribution_max_length = attribution_max_length
        self._stopwords = None
        self._fluff_words = None
        self._lm_models: Dict[str, torch.nn.Module] = {}
        self._lm_tokenizers: Dict[str, object] = {}

    # ── 懒加载 ─────────────────────────────────

    def _load_language_model(self, model_name: str):
        """懒加载 causal LM, 用于 PPL / Attribution NLL 计算."""
        if model_name in self._lm_models:
            return self._lm_tokenizers[model_name], self._lm_models[model_name]
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token

        model = AutoModelForCausalLM.from_pretrained(model_name)
        model.to(self.device)
        model.eval()

        self._lm_tokenizers[model_name] = tokenizer
        self._lm_models[model_name] = model
        return tokenizer, model

    def _get_stopwords(self):
        """获取英文停用词集合."""
        if self._stopwords is not None:
            return self._stopwords

        stopwords = set()

        # ── 尝试从 nltk 加载英文停用词 ──
        try:
            import nltk

            try:
                from nltk.corpus import stopwords as nltk_sw

                stopwords.update(nltk_sw.words("english"))
            except LookupError:
                nltk.download("stopwords", quiet=True)
                from nltk.corpus import stopwords as nltk_sw

                stopwords.update(nltk_sw.words("english"))
        except ImportError:
            pass

        # ── 基本英文停用词 (nltk 不可用时的保底) ──
        basic_en = {
            "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
            "of", "with", "by", "from", "is", "are", "was", "were", "be", "been",
            "being", "have", "has", "had", "do", "does", "did", "will", "would",
            "can", "could", "may", "might", "shall", "should", "not", "no", "nor",
            "i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us",
            "them", "this", "that", "these", "those", "my", "your", "his", "its",
            "our", "their", "what", "which", "who", "whom", "when", "where", "why",
            "how", "all", "each", "every", "both", "few", "more", "most", "other",
            "some", "such", "only", "own", "same", "so", "than", "too", "very",
            "just", "also", "well", "here", "there", "then", "now",
        }
        stopwords.update(basic_en)

        self._stopwords = stopwords
        return stopwords

    def _get_fluff_words(self):
        """获取英文废话/填充词集合."""
        if self._fluff_words is not None:
            return self._fluff_words

        fluff = set()

        # ── 英文填充/元话语词 ──
        en_fluff = {
            "furthermore", "moreover", "nevertheless", "nonetheless",
            "however", "therefore", "consequently", "accordingly",
            "hence", "thus", "indeed", "certainly", "undoubtedly",
            "notably", "interestingly", "importantly", "essentially",
            "basically", "fundamentally", "arguably", "ostensibly",
            "seemingly", "apparently", "evidently", "clearly",
            "obviously", "surely", "truly", "really", "actually",
            "literally", "undeniably", "unquestionably", "invariably",
            "generally", "typically", "usually", "normally",
            "additionally", "similarly", "likewise", "meanwhile",
            "subsequently", "ultimately", "eventually", "finally",
            "overall", "altogether", "inherently", "intrinsically",
            "particular", "specifically", "notably", "especially",
        }
        fluff.update(en_fluff)

        self._fluff_words = fluff
        return fluff

    # ── 基础文本工具 ───────────────────────────

    @staticmethod
    def _split_sentences(text: str) -> List[str]:
        """英文句子拆分."""
        sentences = re.split(r"(?<=[.!?\n])\s*", text)
        return [s.strip() for s in sentences if len(s.strip()) > 0]

    def _tokenize_words(self, text: str) -> List[str]:
        """
        英文词级 tokenization.
        """
        words = []
        tokens = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+(?:\.\d+)?", text)
        for token in tokens:
            clean = token.strip(".,!?;:\"'()[]{}<>-")
            if clean:
                words.append(clean.lower())
        return words

    # ── 各特征计算方法 ─────────────────────────

    def _calc_lm_loss(self, text: str, model_name: str, max_length: int) -> float:
        """使用代理语言模型计算平均 NLL."""
        if not text.strip():
            return 50.0

        tokenizer, model = self._load_language_model(model_name)
        encodings = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
        ).to(self.device)

        with torch.no_grad():
            outputs = model(
                input_ids=encodings["input_ids"],
                attention_mask=encodings.get("attention_mask"),
                labels=encodings["input_ids"],
            )

        return float(outputs.loss.detach().cpu().item())

    def _calc_perplexity(self, text: str) -> float:
        """困惑度: 基于 distilgpt2 计算."""
        if not text.strip():
            return 100000.0  # 空文本返回高困惑度

        loss = self._calc_lm_loss(
            text,
            model_name=self.ppl_model_name,
            max_length=self.max_length,
        )
        ppl = float(np.exp(loss))
        # 数值稳定性截断
        return min(max(ppl, 1.0), 100000.0)

    def _calc_lexical_richness(self, text: str) -> float:
        """词汇丰富度: Type-Token Ratio (unique tokens / total tokens)."""
        words = self._tokenize_words(text)
        if len(words) == 0:
            return 0.0
        return len(set(words)) / len(words)

    def _calc_sent_len_variation(self, text: str) -> float:
        """句长跳变: 相邻句子长度之差的绝对值的均值."""
        sentences = self._split_sentences(text)
        if len(sentences) < 2:
            return 0.0
        lengths = [len(self._tokenize_words(s)) for s in sentences]
        diffs = [abs(lengths[i + 1] - lengths[i]) for i in range(len(lengths) - 1)]
        return float(np.mean(diffs))

    def _calc_sent_len_variance(self, text: str) -> float:
        """句长方差: 句子长度 (token 数) 的方差."""
        sentences = self._split_sentences(text)
        if len(sentences) < 2:
            return 0.0
        lengths = [len(self._tokenize_words(s)) for s in sentences]
        return float(np.var(lengths))

    def _calc_stopword_ratio(self, text: str) -> float:
        """停用词占比: stopwords / total tokens."""
        stopwords = self._get_stopwords()
        words = self._tokenize_words(text)
        if len(words) == 0:
            return 0.0
        stop_count = sum(1 for w in words if w.lower() in stopwords)
        return stop_count / len(words)

    @staticmethod
    def _calc_punct_density(text: str) -> float:
        """标点密度: punctuation chars / total chars."""
        if len(text) == 0:
            return 0.0
        punct_count = len(re.findall(r"[.!?,\';:\"\[\]{}()<>-]", text))
        return punct_count / len(text)

    @staticmethod
    def _calc_special_char_ratio(text: str) -> float:
        """特殊字符占比: non-alnum / total chars."""
        if len(text) == 0:
            return 0.0
        special = re.findall(
            r"[^\w\s.!?,\';:\"\[\]{}()<>-]",
            text,
        )
        return len(special) / len(text)

    def _calc_fluff_ratio(self, text: str) -> float:
        """废话率: filler / total tokens."""
        fluff_words = self._get_fluff_words()
        words = self._tokenize_words(text)
        if len(words) == 0:
            return 0.0
        fluff_count = sum(1 for w in words if w.lower() in fluff_words)
        return fluff_count / len(words)

    def _calc_attribution_features(self, text: str) -> List[float]:
        """
        使用多个轻量代理语言模型计算平均 NLL，
        构成 Lightweight LLMDet 风格的 attribution fingerprint。
        """
        values = []
        for feature_name, model_name in self.proxy_model_specs:
            try:
                nll = self._calc_lm_loss(
                    text,
                    model_name=model_name,
                    max_length=self.attribution_max_length,
                )
            except Exception as exc:
                warnings.warn(
                    f"Attribution proxy model '{model_name}' unavailable, "
                    f"fallback to high NLL for feature '{feature_name}': {exc}"
                )
                nll = 50.0
            values.append(min(max(nll, 0.0), 50.0))
        return values

    def _calc_style_monotony(self, text: str) -> float:
        """文风单调性: 句首词重复度."""
        sentences = self._split_sentences(text)
        if len(sentences) < 2:
            return 0.0
        starters = []
        for s in sentences:
            words = self._tokenize_words(s)
            if words:
                starters.append(words[0].lower())
        if len(starters) == 0:
            return 0.0
        return 1.0 - (len(set(starters)) / len(starters))

    # ── 公开接口 ───────────────────────────────

    def extract_all(self, text: str) -> np.ndarray:
        """从单条文本中提取全部 13 维 fingerprint 特征."""
        statistical_features = [
            self._calc_perplexity(text),
            self._calc_lexical_richness(text),
            self._calc_sent_len_variation(text),
            self._calc_sent_len_variance(text),
            self._calc_stopword_ratio(text),
            self._calc_punct_density(text),
            self._calc_special_char_ratio(text),
            self._calc_fluff_ratio(text),
            self._calc_style_monotony(text),
        ]
        attribution_features = self._calc_attribution_features(text)
        features = statistical_features + attribution_features
        return np.array(features, dtype=np.float32)

    def extract_batch(self, texts: List[str], show_progress: bool = True) -> np.ndarray:
        """
        从文本列表批量提取特征.

        Args:
            texts: 文本列表.
            show_progress: 是否显示进度条 (需要 tqdm).

        Returns:
            np.ndarray, shape (len(texts), 13).
        """
        features = []
        iterator = enumerate(texts)
        if show_progress:
            try:
                from tqdm import tqdm

                iterator = tqdm(iterator, desc="Extracting features")
            except ImportError:
                pass

        for _, text in iterator:
            features.append(self.extract_all(text))

        return np.array(features, dtype=np.float32)

    def get_cache_metadata(self) -> Dict[str, object]:
        """返回与当前 fingerprint 配置绑定的缓存元信息."""
        return {
            "primary_ppl_model": self.ppl_model_name,
            "proxy_model_specs": [
                {"feature_name": feature_name, "model_name": model_name}
                for feature_name, model_name in self.proxy_model_specs
            ],
            "feature_names": list(self.FEATURE_NAMES),
        }


# ──────────────────────────────────────────────
# FeatureNormalizer
# ──────────────────────────────────────────────


class FeatureNormalizer:
    """
    手工特征 Z-score 标准化.
    在训练集上 fit, 再对训练/测试集 transform.

    用法:
        normalizer = FeatureNormalizer()
        normalizer.fit(train_features)           # 计算 mean / std
        train_norm = normalizer.transform(train_features)
        test_norm  = normalizer.transform(test_features)
    """

    def __init__(self):
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None

    def fit(self, features: np.ndarray) -> "FeatureNormalizer":
        """拟合训练集特征的 mean 和 std."""
        self.mean = np.mean(features, axis=0)
        self.std = np.std(features, axis=0)
        # 避免除零: 如果某维方差为 0, 设 std=1 (标准化后为 0)
        self.std[self.std == 0] = 1.0
        return self

    def transform(self, features: np.ndarray) -> np.ndarray:
        """应用 Z-score 标准化: (x - mean) / std."""
        if self.mean is None:
            raise RuntimeError("Normalizer 尚未 fit, 请先调用 .fit()")
        return (features - self.mean) / self.std

    def fit_transform(self, features: np.ndarray) -> np.ndarray:
        """fit + transform 一步完成."""
        self.fit(features)
        return self.transform(features)
