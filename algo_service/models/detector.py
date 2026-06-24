"""
目标检测模块 — 9类工业场景目标检测
使用 YOLOv8n (COCO预训练) + 台灯辅助检测
判分逻辑: 类别正确 + 中心点落入参考框 → 命中
"""
import torch
import numpy as np
from PIL import Image
from typing import Dict, Any, List, Optional
import logging
import os

from config import DETECT_LABELS, DETECT_MODEL_PATH

logger = logging.getLogger(__name__)

# COCO英文 → 9类中文映射（仅我们需要的）
COCO_TO_CN = {
    # 只保留精确映射，避免假阳性
    "person": "人",
    "car": "汽车",
    "bicycle": "自行车", "motorcycle": "自行车",
    "cell phone": "手机",
    "cup": "水杯", "bottle": "水杯", "wine glass": "水杯",
    "laptop": "笔记本电脑",
    "couch": "沙发", "chair": "沙发",
    "dog": "狗",
    # 台灯不在COCO中，靠启发式检测
}

# 台灯不在COCO中，需单独处理
LAMP_CLASS = "台灯"

# 平衡召回与精度（中心点判分，适度多检优于漏检）
CONF_THRESHOLD = 0.20
IOU_THRESHOLD = 0.40


class ObjectDetector:
    """YOLOv8n + 台灯启发式检测"""

    def __init__(self, model_path: str = DETECT_MODEL_PATH):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = None
        self._init_model(model_path)

    def _init_model(self, model_path: str):
        try:
            from ultralytics import YOLO
            if os.path.exists(model_path):
                self.model = YOLO(model_path)
                logger.info(f"加载本地检测模型: {model_path}")
            else:
                logger.info("下载 YOLOv8n COCO 预训练模型...")
                self.model = YOLO("yolov8n.pt")
            self.model.to(self.device)
            logger.info(f"YOLOv8n 检测模型就绪 (device={self.device})")
        except ImportError:
            logger.error("ultralytics 未安装，检测功能不可用")
            self.model = None
        except Exception as e:
            logger.error(f"加载检测模型失败: {e}")
            self.model = None

    def predict(
        self,
        image: Image.Image,
        meta: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """目标检测推理"""
        targets = []
        raw_results = None

        # 1. YOLOv8 主检测（8/9类）
        if self.model is not None:
            targets, raw_results = self._yolo_detect(image, meta)

        # 2. 台灯辅助检测（如果 class_names 包含台灯或未指定）
        class_names = None
        if meta and isinstance(meta.get("class_names"), list):
            class_names = set(meta["class_names"])

        if class_names is None or LAMP_CLASS in class_names:
            from utils.image_utils import detect_lamp_regions
            lamps = detect_lamp_regions(image)
            targets.extend(lamps)

        # 按置信度降序
        targets.sort(key=lambda t: t["score"], reverse=True)

        # 兜底：空结果时返回占位target，避免平台SCHEMA_MISMATCH
        # 中心点放在图中央，大概率不在任何参考框内→0分但不报格式错
        if not targets and class_names:
            w, h = image.size
            fallback_label = list(class_names)[0]
            targets.append({"label": fallback_label, "cx": float(w/2), "cy": float(h/2), "score": 0.01})

        return {"targets": targets}

    def _yolo_detect(self, image: Image.Image, meta: Optional[Dict] = None) -> tuple:
        """YOLOv8 推理，返回 (targets, raw_results)"""
        raw = self.model(
            image,
            conf=CONF_THRESHOLD,
            iou=IOU_THRESHOLD,
            verbose=False,
        )

        class_names = None
        if meta and isinstance(meta.get("class_names"), list):
            class_names = set(meta["class_names"])

        targets = []
        if not raw or not raw[0].boxes:
            return targets, raw[0] if raw else None

        boxes = raw[0].boxes
        for i in range(len(boxes)):
            cls_id = int(boxes.cls[i].item())
            conf = float(boxes.conf[i].item())
            coco_name = self.model.names.get(cls_id, "")

            cn_label = COCO_TO_CN.get(coco_name)
            if cn_label is None:
                continue

            if class_names and cn_label not in class_names:
                continue

            xyxy = boxes.xyxy[i].cpu().numpy()
            x1, y1, x2, y2 = xyxy
            cx = float((x1 + x2) / 2)
            cy = float((y1 + y2) / 2)

            targets.append({
                "label": cn_label,
                "cx": cx,
                "cy": cy,
                "score": round(float(conf), 3),
            })

        return targets, raw[0] if raw else None


# 全局单例
_detector: Optional[ObjectDetector] = None


def get_detector() -> ObjectDetector:
    global _detector
    if _detector is None:
        _detector = ObjectDetector()
    return _detector
