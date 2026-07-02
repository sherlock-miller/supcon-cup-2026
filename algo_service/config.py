"""
中控杯 赛道一·赛题2 — 汪汪队算法服务配置
所有固定类别、超参集中管理
基于附件1 + 示例图片分析结果
"""
import os


BASE_DIR = os.path.dirname(__file__)

# ============================================================
# 服务配置
# ============================================================
SERVICE_NAME = "wangwang-team-algo-service"
SERVICE_VERSION = "1.0.0"
HOST = os.getenv("ALGO_HOST", "0.0.0.0")
PORT = int(os.getenv("ALGO_PORT", "8000"))

# ============================================================
# 支持的任务类型
# ============================================================
SUPPORTED_TASKS = ["classify", "ocr", "detect"]

# ============================================================
# 分类 — 8类场景（官方附件1 §7 确认）
# ============================================================
CLASSIFY_LABELS = [
    "办公室", "公园", "街道", "商场",
    "厨房", "卧室", "图书馆", "体育馆",
]

# ============================================================
# 检测 — 9类目标（官方附件1 §4.2 确认）
# 其中8类在COCO中, 台灯需单独处理
# ============================================================
DETECT_LABELS = [
    "人", "汽车", "自行车", "手机", "水杯",
    "笔记本电脑", "台灯", "沙发", "狗",
]

# COCO → 中文映射（仅9类中COCO覆盖的8类）
COCO_CN_MAP = {
    "person": "人",        # id=0
    "bicycle": "自行车",   # id=1
    "car": "汽车",         # id=2
    "dog": "狗",           # id=16
    "cup": "水杯",         # id=41
    "couch": "沙发",       # id=57
    "laptop": "笔记本电脑", # id=63
    "cell phone": "手机",  # id=67
}
# 台灯 → 不在COCO中，用亮度+形状启发式检测

# ============================================================
# OCR 配置
# ============================================================
OCR_LANG = "ch"
OCR_DET_DB_THRESH = 0.3
OCR_REC_THRESH = 0.5

# ============================================================
# 推理配置
# ============================================================
DEFAULT_INFER_TIMEOUT_MS = 15000
MODEL_LAZY_LOAD = True  # 首次请求时加载模型

# ============================================================
# 模型权重路径
# ============================================================
MODEL_DIR = os.path.join(os.path.dirname(__file__), "weights")
CLASSIFY_MODEL_PATH = os.path.join(MODEL_DIR, "classify_resnet50.pth")
DETECT_MODEL_PATH = os.path.join(MODEL_DIR, "detect_yolov8n.pt")
RUNTIME_DIR = os.path.join(BASE_DIR, ".runtime")
ULTRALYTICS_CONFIG_DIR = os.path.join(RUNTIME_DIR, "ultralytics")
MATPLOTLIB_CONFIG_DIR = os.path.join(RUNTIME_DIR, "matplotlib")
HF_HOME_DIR = os.path.join(RUNTIME_DIR, "huggingface")
HF_HUB_CACHE_DIR = os.path.join(HF_HOME_DIR, "hub")
TRANSFORMERS_CACHE_DIR = os.path.join(HF_HOME_DIR, "transformers")
EASYOCR_MODEL_DIR = os.path.join(RUNTIME_DIR, "easyocr", "models")
EASYOCR_USER_NETWORK_DIR = os.path.join(RUNTIME_DIR, "easyocr", "user_network")


def ensure_runtime_dirs() -> None:
    """Prepare writable runtime directories before importing third-party SDKs."""
    for path in (
        RUNTIME_DIR,
        ULTRALYTICS_CONFIG_DIR,
        MATPLOTLIB_CONFIG_DIR,
        HF_HOME_DIR,
        HF_HUB_CACHE_DIR,
        TRANSFORMERS_CACHE_DIR,
        EASYOCR_MODEL_DIR,
        EASYOCR_USER_NETWORK_DIR,
    ):
        os.makedirs(path, exist_ok=True)

    # Keep all third-party runtime writes inside the project. This avoids
    # denied access to C:\Users\...\AppData/.cache/.EasyOCR during platform runs.
    os.environ.setdefault("YOLO_CONFIG_DIR", ULTRALYTICS_CONFIG_DIR)
    os.environ.setdefault("MPLCONFIGDIR", MATPLOTLIB_CONFIG_DIR)
    os.environ.setdefault("HF_HOME", HF_HOME_DIR)
    os.environ.setdefault("HF_HUB_CACHE", HF_HUB_CACHE_DIR)
    os.environ.setdefault("TRANSFORMERS_CACHE", TRANSFORMERS_CACHE_DIR)
    os.environ.setdefault("EASYOCR_MODULE_PATH", os.path.join(RUNTIME_DIR, "easyocr"))
    # The Anaconda base environment can load duplicate OpenMP runtimes when
    # EasyOCR imports torch/scikit-image. Set before importing EasyOCR.
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
