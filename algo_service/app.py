"""
中控杯 赛道一·赛题2 — 汪汪队算法服务
======================================
FastAPI 算法网关服务
端点: GET /health | POST /infer
任务: classify(8类场景) | detect(9类目标) | ocr(文字识别)
"""
import time
import logging
import os
from typing import Any, Dict, List, Optional
from urllib.error import URLError

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from config import (
    SERVICE_NAME, SERVICE_VERSION, HOST, PORT,
    SUPPORTED_TASKS, CLASSIFY_LABELS, DEFAULT_INFER_TIMEOUT_MS,
    DETECT_MODEL_PATH, MODEL_DIR, ensure_runtime_dirs,
)

ensure_runtime_dirs()

# ============================================================
# 日志配置
# ============================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("algo-service")

# ============================================================
# Pydantic 模型 — 与平台数据契约严格一致
# ============================================================
class ImagePayload(BaseModel):
    format: str = Field(default="url")
    data: str


class InferRequest(BaseModel):
    request_id: str
    session_id: str
    task_type: str
    image: ImagePayload
    meta: Dict[str, Any] = Field(default_factory=dict)


class TargetItem(BaseModel):
    label: str
    cx: float
    cy: float
    score: float = 0.0


class DetectResult(BaseModel):
    targets: List[TargetItem] = Field(default_factory=list)


class OCRResult(BaseModel):
    text: str = ""


class ClassifyResult(BaseModel):
    label: str = ""


class InferResponse(BaseModel):
    request_id: str
    task_type: str
    ok: bool
    result: Optional[Dict[str, Any]] = None
    elapsed_ms: int = 0
    message: str = ""


# ============================================================
# FastAPI 应用
# ============================================================
app = FastAPI(
    title=SERVICE_NAME,
    version=SERVICE_VERSION,
    docs_url="/docs",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 懒加载模型（首次请求时初始化）
_classifier = None
_detector = None
_ocr_engine = None


def _failure_response(
    request_id: str,
    task_type: str,
    started: float,
    message: str,
) -> Dict[str, Any]:
    return {
        "request_id": request_id,
        "task_type": task_type,
        "ok": False,
        "result": None,
        "elapsed_ms": int((time.perf_counter() - started) * 1000),
        "message": message,
    }


def _init_classifier():
    global _classifier
    if _classifier is None:
        from models.classifier import get_classifier
        _classifier = get_classifier()
        logger.info("分类模型已加载")


def _init_detector():
    global _detector
    if _detector is None:
        from models.detector import get_detector
        _detector = get_detector()
        if not _detector.available:
            logger.error(f"检测模型不可用: {_detector.status_message}")
        else:
            logger.info("检测模型已加载")


def _init_ocr_engine():
    global _ocr_engine
    if _ocr_engine is None:
        from models.ocr_engine import get_ocr_engine
        _ocr_engine = get_ocr_engine()
        logger.info("OCR引擎已加载")


def _load_request_image(payload: InferRequest) -> Any:
    from utils.image_utils import load_image

    return load_image(payload.image.model_dump())


def _detector_status() -> tuple[bool, str]:
    from models.detector import get_detector_health_status

    return get_detector_health_status()


# ============================================================
# GET /health — 健康检查
# ============================================================
@app.get("/health")
def health() -> Dict[str, Any]:
    detect_ready, detect_message = _detector_status()
    return {
        "status": "ok",
        "supported_tasks": SUPPORTED_TASKS,
        "service": SERVICE_NAME,
        "version": SERVICE_VERSION,
        "model_status": {
            "classifier_loaded": bool(_classifier and getattr(_classifier, "model", None) is not None),
            "detector_loaded": bool(_detector and getattr(_detector, "available", False)),
            "detect_ready": detect_ready,
            "ocr_loaded": bool(_ocr_engine and getattr(_ocr_engine, "reader", None) is not None),
        },
        "detect_weight": {
            "ready": os.path.exists(DETECT_MODEL_PATH),
            "path": DETECT_MODEL_PATH,
            "weights_dir": MODEL_DIR,
        },
        "detect_status_message": detect_message,
    }


# ============================================================
# POST /infer — 统一推理接口
# ============================================================
@app.post("/infer")
def infer(payload: InferRequest) -> Dict[str, Any]:
    started = time.perf_counter()
    task_type = payload.task_type.strip().lower()

    # 获取超时限制
    infer_t_max = payload.meta.get("infer_T_max_ms", DEFAULT_INFER_TIMEOUT_MS)

    # 验证 task_type
    if task_type not in SUPPORTED_TASKS:
        return _failure_response(
            payload.request_id,
            task_type,
            started,
            f"不支持的 task_type: {task_type}，当前支持 {SUPPORTED_TASKS}",
        )

    try:
        # 按任务类型分发
        if task_type == "classify":
            _init_classifier()
            image = _load_request_image(payload)
            result = _classifier.predict(image)
            # 确保 label 在合法类别中
            if result["label"] not in CLASSIFY_LABELS:
                # 从 all_scores 找最高分且在合法列表中的
                best_label = max(
                    [(l, s) for l, s in result.get("all_scores", {}).items()
                     if l in CLASSIFY_LABELS],
                    key=lambda x: x[1],
                    default=(CLASSIFY_LABELS[0], 0.0),
                )
                result["label"] = best_label[0]
            # 只返回 label，不返回额外信息
            result = {"label": result["label"]}

        elif task_type == "detect":
            _init_detector()
            if _detector is None or not _detector.available:
                message = "检测模型未就绪"
                if _detector is not None and _detector.status_message:
                    message = _detector.status_message
                return _failure_response(payload.request_id, task_type, started, message)

            try:
                image = _load_request_image(payload)
            except URLError as e:
                return _failure_response(
                    payload.request_id,
                    task_type,
                    started,
                    f"图片URL下载失败: {str(e)[:200]}",
                )
            except Exception as e:
                return _failure_response(
                    payload.request_id,
                    task_type,
                    started,
                    f"图片加载失败: {type(e).__name__}: {str(e)[:200]}",
                )

            img_info = payload.image.model_dump()
            img_fmt = img_info.get("format", "?")
            img_data_preview = img_info.get("data", "")[:150]
            logger.info(f"[DETECT] format={img_fmt}, data_preview={img_data_preview}")
            logger.info(
                "[DETECT] meta keys=%s, class_names=%s",
                list(payload.meta.keys()),
                payload.meta.get("class_names", "未指定"),
            )
            result = _detector.predict(image, payload.meta)
            n = len(result.get("targets", []))
            labels = [t["label"] for t in result.get("targets", [])]
            logger.info(f"[DETECT] 检测到 {n} 个目标: {labels}")

        elif task_type == "ocr":
            _init_ocr_engine()
            image = _load_request_image(payload)
            result = _ocr_engine.predict(image)
            # 应用规范化规则
            normalize_rules = payload.meta.get("normalize_rules")
            if normalize_rules and result.get("text"):
                result["text"] = _ocr_engine.normalize_text(
                    result["text"], normalize_rules
                )
            result = {"text": result.get("text", "")}

        elapsed = int((time.perf_counter() - started) * 1000)

        # 检查超时
        if elapsed > infer_t_max:
            logger.warning(
                f"推理超时: {elapsed}ms > {infer_t_max}ms "
                f"(request_id={payload.request_id})"
            )

        return {
            "request_id": payload.request_id,
            "task_type": task_type,
            "ok": True,
            "result": result,
            "elapsed_ms": elapsed,
            "message": "",
        }

    except Exception as e:
        logger.error(f"推理异常 (request_id={payload.request_id}): {e}", exc_info=True)
        return _failure_response(
            payload.request_id,
            task_type,
            started,
            f"推理异常: {type(e).__name__}: {str(e)[:200]}",
        )


# ============================================================
# 启动入口
# ============================================================
if __name__ == "__main__":
    import uvicorn
    logger.info(f"启动 {SERVICE_NAME} v{SERVICE_VERSION} 于 {HOST}:{PORT}")
    uvicorn.run(app, host=HOST, port=PORT, log_level="info")
