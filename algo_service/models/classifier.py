"""
图像分类模块 — CLIP 零样本场景分类
无需训练数据，直接匹配中文类别描述
"""
import numpy as np
from PIL import Image
from typing import Dict, Any, Optional
import logging
import os
from pathlib import Path

from config import CLASSIFY_LABELS, HF_HUB_CACHE_DIR, ensure_runtime_dirs
from models.local_fallbacks import classify_offline

logger = logging.getLogger(__name__)

# 多模板中文prompt — 每个类别用多个描述，取平均embedding
# CLIP原生支持中文，无需翻译
SCENE_PROMPT_TEMPLATES = {
    "办公室": [
        "a photo of an office with desks and computers",
        "an open plan office workspace with cubicles",
        "办公室内部，有办公桌和电脑的办公空间",
    ],
    "公园": [
        "a photo of an outdoor park with trees grass and paths",
        "a natural landscape in a public park with greenery",
        "户外公园的自然景观，有树木和绿地",
    ],
    "街道": [
        "a photo of a city street with buildings and vehicles",
        "an urban street scene with roads and traffic",
        "城市街道，有马路和建筑物的街景",
    ],
    "商场": [
        "a photo of a shopping mall interior with stores",
        "an indoor shopping center with retail shops",
        "购物中心内部，商场里的店铺和走廊",
    ],
    "厨房": [
        "a photo of a kitchen with cabinets stove and counters",
        "a residential kitchen interior for cooking",
        "家庭厨房内部，有橱柜和灶台",
    ],
    "卧室": [
        "a photo of a bedroom with a bed and furniture",
        "a sleeping room with bedding and wardrobe",
        "卧室内部，有床和衣柜的睡觉房间",
    ],
    "图书馆": [
        "a photo of a library interior with bookshelves and reading area",
        "a quiet study space filled with books and desks",
        "图书馆内部，有书架和阅读区的空间",
    ],
    "体育馆": [
        "a photo of an indoor sports stadium or gymnasium",
        "a large indoor arena for sports games with seating",
        "室内体育馆，运动比赛用的场馆",
    ],
}


class CLIPClassifier:
    """CLIP 零样本场景分类器 — 8类工业/生活场景"""

    def __init__(self):
        self.device = "cpu"
        self.labels = CLASSIFY_LABELS
        self.model = None
        self.processor = None
        self.text_embeddings = None
        self.available = False
        self.status_message = "CLIP 尚未初始化"
        self._init_model()

    def _init_model(self):
        try:
            ensure_runtime_dirs()
            allow_download = os.getenv("ALGO_ALLOW_MODEL_DOWNLOAD", "0") == "1"
            if not allow_download and not self._has_local_clip_cache():
                raise RuntimeError(
                    "未发现本地 CLIP 缓存；如需赛前下载请设置 ALGO_ALLOW_MODEL_DOWNLOAD=1"
                )

            import torch
            from transformers import CLIPProcessor, CLIPModel
            model_name = "openai/clip-vit-base-patch32"
            if not allow_download:
                os.environ.setdefault("HF_HUB_OFFLINE", "1")
                os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            logger.info(f"加载 CLIP 模型: {model_name}")
            self.model = CLIPModel.from_pretrained(
                model_name,
                cache_dir=HF_HUB_CACHE_DIR,
                local_files_only=not allow_download,
            ).to(self.device)
            self.processor = CLIPProcessor.from_pretrained(
                model_name,
                cache_dir=HF_HUB_CACHE_DIR,
                local_files_only=not allow_download,
            )
            self.model.eval()

            # 预计算8类文本嵌入 — 多模板取平均
            all_embeddings = []
            for label in self.labels:
                templates = SCENE_PROMPT_TEMPLATES[label]
                text_inputs = self.processor(text=templates, return_tensors="pt", padding=True).to(self.device)
                with torch.no_grad():
                    text_emb = self.model.get_text_features(**text_inputs)
                    if hasattr(text_emb, 'pooler_output'):
                        text_emb = text_emb.pooler_output
                    text_emb = torch.nn.functional.normalize(text_emb, dim=-1)
                    # 多模板平均
                    avg_emb = text_emb.mean(dim=0, keepdim=True)
                    avg_emb = torch.nn.functional.normalize(avg_emb, dim=-1)
                    all_embeddings.append(avg_emb)
            self.text_embeddings = torch.cat(all_embeddings, dim=0)
            self.available = True
            self.status_message = f"CLIP 分类器就绪: {model_name}"
            logger.info(f"CLIP 分类器就绪 (device={self.device}, classes={len(self.labels)})")
            self._warmup()
        except Exception as e:
            self.status_message = f"CLIP 加载失败，使用本地离线兜底: {e}"
            logger.error(self.status_message)
            self.model = None

    @staticmethod
    def _has_local_clip_cache() -> bool:
        cache_root = Path(HF_HUB_CACHE_DIR) / "models--openai--clip-vit-base-patch32" / "snapshots"
        return cache_root.exists() and any(cache_root.glob("*/config.json"))

    def _warmup(self):
        try:
            dummy = Image.new("RGB", (224, 224))
            _ = self.predict(dummy)
            logger.info("CLIP 预热完成")
        except Exception:
            pass

    def predict(self, image: Image.Image) -> Dict[str, Any]:
        """CLIP 零样本分类"""
        if self.model is None:
            return classify_offline(image, self.labels)

        # 低光照增强
        import torch
        from utils.image_utils import preprocess_for_classify
        image = preprocess_for_classify(image)

        # 图片编码
        img_inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            img_emb = self.model.get_image_features(**img_inputs)
            if hasattr(img_emb, 'pooler_output'):
                img_emb = img_emb.pooler_output
            img_emb = torch.nn.functional.normalize(img_emb, dim=-1)

        # 余弦相似度
        logits = (100.0 * img_emb @ self.text_embeddings.T).squeeze(0)
        probs = torch.softmax(logits, dim=0).cpu().numpy()

        top_idx = int(np.argmax(probs))
        return {
            "label": self.labels[top_idx],
            "confidence": float(probs[top_idx]),
            "all_scores": {label: float(p) for label, p in zip(self.labels, probs)},
        }


_classifier: Optional[CLIPClassifier] = None


def get_classifier() -> CLIPClassifier:
    global _classifier
    if _classifier is None:
        _classifier = CLIPClassifier()
    return _classifier
