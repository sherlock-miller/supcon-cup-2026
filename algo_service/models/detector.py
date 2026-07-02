"""
目标检测模块 — 9类工业场景目标检测
使用本地 YOLOv8n 权重 + 台灯辅助检测
判分逻辑: 类别正确 + 中心点落入参考框 → 命中
"""
import logging
import os
import shutil
import tempfile
import threading
from typing import Any, Dict, Optional
from urllib.request import Request, urlopen

from PIL import Image
import torch

from config import DETECT_MODEL_PATH, DETECT_MODEL_URL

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
    """本地 YOLOv8n + 台灯启发式检测"""

    def __init__(self, model_path: str = DETECT_MODEL_PATH):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = None
        self.available = False
        self.predict_lock = threading.Lock()
        self.status_message = ""
        self.warmed_up = False
        self.model_path = model_path
        self._init_model(model_path)

    def _init_model(self, model_path: str):
        if not os.path.exists(model_path):
            self.status_message = (
                f"未发现检测权重: {model_path}。"
                "请先将 detect_yolov8n.pt 放到 algo_service/weights/，"
                "或运行准备检测权重.py 赛前下载。"
            )
            logger.warning(self.status_message)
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
        """首次串行预热，避免并发请求同时触发 YOLO 内部 setup/fuse。"""
        if self.model is None or self.warmed_up:
            return

        dummy = Image.new("RGB", (640, 640), color=(127, 127, 127))
        with self.predict_lock:
            # 用与正式推理一致的入口完成 predictor 初始化
            self.model(
                dummy,
                conf=CONF_THRESHOLD,
                iou=IOU_THRESHOLD,
                verbose=False,
            )
            self.warmed_up = True
            logger.info("检测模型预热完成")

    def predict(
        self,
        image: Image.Image,
        meta: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """目标检测推理"""
        if not self.available or self.model is None:
            raise RuntimeError(self.status_message or "检测模型未就绪")

        with self.predict_lock:
            targets = []

            # 1. YOLOv8 主检测（8/9类）
            targets, _ = self._yolo_detect(image, meta)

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
_detector_lock = threading.Lock()


def get_detector() -> ObjectDetector:
    global _detector
    if _detector is None:
        with _detector_lock:
            if _detector is None:
                _detector = ObjectDetector()
    return _detector


def get_detector_health_status(model_path: str = DETECT_MODEL_PATH) -> tuple[bool, str]:
    """返回 detect 当前是否应在 /health 中声明可用。"""
    global _detector

    if _detector is not None:
        return _detector.available, _detector.status_message

    if not os.path.exists(model_path):
        return False, f"未发现检测权重: {model_path}"

    try:
        import ultralytics  # noqa: F401
    except ImportError:
        return False, "ultralytics 未安装，detect 当前不可用"

    return True, f"检测权重已发现: {model_path}"


def download_detector_weights(
    target_path: str = DETECT_MODEL_PATH,
    source_url: str = DETECT_MODEL_URL,
) -> str:
    """赛前辅助：手动下载检测权重到本地。"""
    os.makedirs(os.path.dirname(target_path), exist_ok=True)

    req = Request(
        source_url,
        headers={"User-Agent": "Mozilla/5.0"},
    )
    tmp_path = None

    try:
        with urlopen(req, timeout=120) as resp:
            with tempfile.NamedTemporaryFile(
                delete=False,
                dir=os.path.dirname(target_path),
                suffix=".part",
            ) as tmp_file:
                shutil.copyfileobj(resp, tmp_file)
                tmp_path = tmp_file.name
        os.replace(tmp_path, target_path)
        logger.info(f"检测权重已下载到: {target_path}")
        return target_path
    except Exception:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise
