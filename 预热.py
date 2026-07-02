"""
中控杯 汪汪队 — 一键预热脚本
"""
import base64
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent
SERVICE_DIR = ROOT_DIR / "algo_service"
SAMPLE_DIR = ROOT_DIR / "file_初赛图像识别示例图片_20260610114326" / "示例图片"
SERVICE_PYTHON = SERVICE_DIR / ".venv" / "Scripts" / "python.exe"
DETECT_WEIGHT = SERVICE_DIR / "weights" / "detect_yolov8n.pt"
YOLO_CONFIG_DIR = SERVICE_DIR / ".runtime" / "ultralytics"
MPL_CONFIG_DIR = SERVICE_DIR / ".runtime" / "matplotlib"
HF_HOME_DIR = SERVICE_DIR / ".runtime" / "huggingface"
HF_HUB_CACHE_DIR = HF_HOME_DIR / "hub"
TRANSFORMERS_CACHE_DIR = HF_HOME_DIR / "transformers"
EASYOCR_DIR = SERVICE_DIR / ".runtime" / "easyocr"
EASYOCR_MODEL_DIR = EASYOCR_DIR / "models"
EASYOCR_USER_NETWORK_DIR = EASYOCR_DIR / "user_network"
PORT = 8000
BASE_URL = f"http://127.0.0.1:{PORT}"


def run(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}")
    sys.stdout.flush()


def kill_old_service():
    r = run("netstat -ano | findstr :8000 | findstr LISTENING")
    killed = False
    for line in r.stdout.strip().splitlines():
        parts = line.split()
        if len(parts) >= 5:
            run(f"taskkill /F /PID {parts[-1]}")
            killed = True
    if killed:
        log("已停止旧服务进程")
        time.sleep(2)


def start_service():
    if not DETECT_WEIGHT.exists():
        log(f"ERROR: 未找到检测权重: {DETECT_WEIGHT}")
        return False
    if not SAMPLE_DIR.exists():
        log(f"ERROR: 未找到示例图片目录: {SAMPLE_DIR}")
        return False

    for path in (
        YOLO_CONFIG_DIR,
        MPL_CONFIG_DIR,
        HF_HOME_DIR,
        HF_HUB_CACHE_DIR,
        TRANSFORMERS_CACHE_DIR,
        EASYOCR_DIR,
        EASYOCR_MODEL_DIR,
        EASYOCR_USER_NETWORK_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)
    service_python = resolve_service_python()
    env = {
        **os.environ,
        "HF_ENDPOINT": "https://hf-mirror.com",
        "YOLO_CONFIG_DIR": str(YOLO_CONFIG_DIR),
        "MPLCONFIGDIR": str(MPL_CONFIG_DIR),
        "HF_HOME": str(HF_HOME_DIR),
        "HF_HUB_CACHE": str(HF_HUB_CACHE_DIR),
        "TRANSFORMERS_CACHE": str(TRANSFORMERS_CACHE_DIR),
        "EASYOCR_MODULE_PATH": str(EASYOCR_DIR),
        "KMP_DUPLICATE_LIB_OK": "TRUE",
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
    }
    logfile = open(SERVICE_DIR / "server.log", "w", encoding="utf-8")

    log("启动算法服务...")
    subprocess.Popen(
        [str(service_python), "-B", "app.py"],
        cwd=str(SERVICE_DIR),
        env=env,
        stdout=logfile,
        stderr=logfile,
    )
    for _ in range(30):
        try:
            urlopen(f"{BASE_URL}/health", timeout=2)
            log("服务已就绪")
            return True
        except Exception:
            time.sleep(1)
    log("ERROR: 服务启动超时")
    return False


def resolve_service_python():
    configured = os.getenv("ALGO_PYTHON", "").strip()
    if configured:
        return Path(configured)
    if SERVICE_PYTHON.exists():
        return SERVICE_PYTHON
    return Path(sys.executable)


def post_infer(task_type, image_payload, meta=None, timeout=180):
    data = json.dumps({
        "request_id": f"warmup-{task_type}",
        "session_id": "warmup",
        "task_type": task_type,
        "image": image_payload,
        "meta": meta or {},
    }).encode("utf-8")
    req = Request(f"{BASE_URL}/infer", data=data, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def image_to_base64(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def warmup_classify():
    log("预热分类模型(CLIP)...")
    img = Image.new("RGB", (224, 224), color=(80, 140, 200))
    resp = post_infer(
        "classify",
        {"format": "base64", "data": image_to_base64(img)},
        {"class_names": ["办公室", "公园", "街道", "商场", "厨房", "卧室", "图书馆", "体育馆"]},
        timeout=180,
    )
    label = (resp.get("result") or {}).get("label")
    ok = bool(resp.get("ok")) and bool(label)
    log(f"  分类模型: {'OK' if ok else 'FAIL'}, label={label}")
    return ok


def warmup_detect():
    log("预热检测模型(YOLOv8n)...")
    b64 = base64.b64encode((SAMPLE_DIR / "detect l1.png").read_bytes()).decode()
    resp = post_infer(
        "detect",
        {"format": "base64", "data": b64},
        {"coord_mode": "pixel", "class_names": ["人", "汽车", "自行车", "手机", "水杯", "笔记本电脑", "台灯", "沙发", "狗"]},
        timeout=180,
    )
    targets = (resp.get("result") or {}).get("targets", [])
    health = json.loads(urlopen(f"{BASE_URL}/health", timeout=10).read().decode("utf-8"))
    detect_ready = health.get("model_status", {}).get("detect_ready", False)
    ok = bool(resp.get("ok")) and detect_ready
    log(f"  检测模型: {'OK' if ok else 'FAIL'}, detect_ready={detect_ready}, targets={len(targets)}")
    return ok


def warmup_ocr():
    log("预热OCR模型(EasyOCR)...")
    b64 = base64.b64encode((SAMPLE_DIR / "ocr l1.png").read_bytes()).decode()
    resp = post_infer("ocr", {"format": "base64", "data": b64}, {"language_hint": "zh"})
    text = (resp.get("result") or {}).get("text", "")
    ok = bool(resp.get("ok")) and bool(text)
    log(f"  OCR模型: {'OK' if ok else 'FAIL'}, text={text}")
    return ok


def main():
    print("=" * 50)
    print("  汪汪队 算法服务 一键预热")
    print(f"  时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 50)

    kill_old_service()
    if not start_service():
        return 1

    results = {
        "classify": warmup_classify(),
        "detect": warmup_detect(),
        "ocr": warmup_ocr(),
    }
    print("\n" + "=" * 50)
    print("  验证结果:")
    for task, ok in results.items():
        print(f"    {task}: {'[OK]' if ok else '[FAIL]'}")
    print("=" * 50)
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
