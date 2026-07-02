"""
目标检测模块 — 9类工业场景目标检测
使用本地 YOLOv8n 权重 + 台灯辅助检测
判分逻辑: 类别正确 + 中心点落入参考框 → 命中
"""
import logging
import os
import threading
from typing import Any, Dict, Optional

import torch
from PIL import Image

from config import DETECT_MODEL_PATH, ensure_runtime_dirs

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

DETECT_LABELS_CN = {"人", "汽车", "自行车", "手机", "水杯", "笔记本电脑", "台灯", "沙发", "狗"}
REQUEST_CLASS_ALIASES = {
    "person": "人",
    "people": "人",
    "human": "人",
    "car": "汽车",
    "automobile": "汽车",
    "vehicle": "汽车",
    "bicycle": "自行车",
    "bike": "自行车",
    "motorcycle": "自行车",
    "cell phone": "手机",
    "phone": "手机",
    "mobile phone": "手机",
    "cup": "水杯",
    "bottle": "水杯",
    "wine glass": "水杯",
    "water cup": "水杯",
    "laptop": "笔记本电脑",
    "notebook": "笔记本电脑",
    "sofa": "沙发",
    "couch": "沙发",
    "chair": "沙发",
    "dog": "狗",
    "lamp": "台灯",
    "desk lamp": "台灯",
    "table lamp": "台灯",
}

# 平衡召回与精度（中心点判分，适度多检优于漏检）
CONF_THRESHOLD = 0.20
IOU_THRESHOLD = 0.40
FALLBACK_CONF_THRESHOLD = 0.05
FALLBACK_IMGSZ = 960


class ObjectDetector:
    """本地 YOLOv8n + 台灯启发式检测"""

    def __init__(self, model_path: str = DETECT_MODEL_PATH):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = None
        self.available = False
        self.model_path = model_path
        self.status_message = ""
        self.warmed_up = False
        self.predict_lock = threading.Lock()
        self._init_model(model_path)

    def _init_model(self, model_path: str):
        ensure_runtime_dirs()
        if not os.path.exists(model_path):
            self.status_message = f"未发现检测权重: {model_path}"
            logger.error(self.status_message)
            return

        try:
            from ultralytics import YOLO

            self.model = YOLO(model_path)
            logger.info(f"加载本地检测模型: {model_path}")
            self.model.to(self.device)
            self._warmup_model()
            self.available = True
            self.status_message = f"检测模型就绪: {model_path}"
            logger.info(
                f"YOLOv8n 检测模型就绪 (device={self.device}, warmed_up={self.warmed_up})"
            )
        except ImportError:
            self.status_message = "ultralytics 未安装，检测功能不可用"
            logger.error(self.status_message)
            self.model = None
        except Exception as e:
            self.status_message = f"加载检测模型失败: {e}"
            logger.error(self.status_message)
            self.model = None

    def _warmup_model(self):
        """Initialize YOLO predictor before the first real request."""
        if self.model is None or self.warmed_up:
            return

        dummy = Image.new("RGB", (640, 640), color=(127, 127, 127))
        with self.predict_lock:
            self.model(dummy, conf=CONF_THRESHOLD, iou=IOU_THRESHOLD, verbose=False)
            self.warmed_up = True

    def predict(
        self,
        image: Image.Image,
        meta: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """目标检测推理"""
        if not self.available or self.model is None:
            raise RuntimeError(self.status_message or "检测模型未就绪")

        with self.predict_lock:
            # 1. YOLOv8 主检测（8/9类）
            targets, _ = self._yolo_detect(image, meta)
            if not targets:
                logger.info("YOLO 首轮无目标，使用低阈值/大尺寸重试")
                targets, _ = self._yolo_detect(
                    image,
                    meta,
                    conf_threshold=FALLBACK_CONF_THRESHOLD,
                    imgsz=FALLBACK_IMGSZ,
                )

            # 2. 台灯辅助检测（如果 class_names 包含台灯或未指定）
            class_names = _requested_cn_classes(meta)

            if class_names is None or LAMP_CLASS in class_names:
                from utils.image_utils import detect_lamp_regions
                lamps = detect_lamp_regions(image)
                targets.extend(lamps)

            targets.sort(key=lambda t: t["score"], reverse=True)

        return {"targets": targets}

    def _yolo_detect(
        self,
        image: Image.Image,
        meta: Optional[Dict] = None,
        conf_threshold: float = CONF_THRESHOLD,
        imgsz: Optional[int] = None,
    ) -> tuple:
        """YOLOv8 推理，返回 (targets, raw_results)"""
        kwargs = {
            "conf": conf_threshold,
            "iou": IOU_THRESHOLD,
            "verbose": False,
        }
        if imgsz:
            kwargs["imgsz"] = imgsz
        raw = self.model(
            image,
            **kwargs,
        )

        class_names = _requested_cn_classes(meta)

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


def _requested_cn_classes(meta: Optional[Dict[str, Any]]) -> Optional[set[str]]:
    """Normalize platform class_names to Chinese labels.

    Some gateways send English labels or demo labels. If no known contest label
    is found, do not filter YOLO output; filtering to an unrelated list causes
    valid detections to become an empty result.
    """
    if not meta or not isinstance(meta.get("class_names"), list):
        return None

    normalized = set()
    for item in meta["class_names"]:
        name = str(item).strip()
        if not name:
            continue
        if name in DETECT_LABELS_CN:
            normalized.add(name)
            continue
        alias = REQUEST_CLASS_ALIASES.get(name.lower())
        if alias:
            normalized.add(alias)

    return normalized or None


# 全局单例
_detector: Optional[ObjectDetector] = None
_detector_lock = threading.Lock()


def get_detector() -> ObjectDetector:
    global _detector
    if _detector is None:
        with _detector_lock:
            if _detector is None:
                _detector = ObjectDetector()
    return _detector


def get_detector_health_status(model_path: str = DETECT_MODEL_PATH) -> tuple[bool, str]:
    global _detector

    if _detector is not None:
        return _detector.available, _detector.status_message

    if not os.path.exists(model_path):
        return False, f"未发现检测权重: {model_path}"

    try:
        ensure_runtime_dirs()
        import ultralytics  # noqa: F401
    except ImportError:
        return False, "ultralytics 未安装，detect 当前不可用"
    except Exception as e:
        return False, f"ultralytics 初始化失败: {e}"

    return True, f"检测权重已发现: {model_path}"
