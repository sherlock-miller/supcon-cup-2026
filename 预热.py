"""
中控杯 汪汪队 — 一键预热脚本
============================
明早开赛前运行此脚本:
  1. 启动算法服务
  2. 预热 CLIP + YOLO + OCR 三个模型
  3. 验证所有接口正确响应

用法: python 预热.py
"""
import base64
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import urlopen, Request
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent
SERVICE_DIR = ROOT_DIR / "algo_service"
SAMPLE_DIR = ROOT_DIR / "file_初赛图像识别示例图片_20260610114326" / "示例图片"
DETECT_WEIGHT_PATH = SERVICE_DIR / "weights" / "detect_yolov8n.pt"
PORT = 8000
BASE_URL = f"http://127.0.0.1:{PORT}"


def run(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}")
    sys.stdout.flush()


def service_online() -> bool:
    try:
        urlopen(f"{BASE_URL}/health", timeout=2)
        return True
    except Exception:
        return False


def start_service():
    """启动算法服务"""
    if service_online():
        log("检测到已有服务在线，复用现有实例")
        return True

    log("启动算法服务...")
    env = {"HF_ENDPOINT": "https://hf-mirror.com"}
    logfile = open(SERVICE_DIR / "server.log", "w")
    subprocess.Popen(
        [sys.executable, "-B", "app.py"],
        cwd=SERVICE_DIR,
        env={**os.environ, **env},
        stdout=logfile,
        stderr=logfile,
    )
    # 等待服务就绪
    for _ in range(20):
        if service_online():
            log("服务已就绪")
            return True
        time.sleep(1)
    log("ERROR: 服务启动超时")
    return False


def warmup_classify():
    """预热CLIP分类器"""
    log("预热分类模型(CLIP)...")
    img = Image.new("RGB", (224, 224), color=(80, 140, 200))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()

    data = json.dumps({
        "request_id": "warmup-classify",
        "session_id": "s",
        "task_type": "classify",
        "image": {"format": "base64", "data": b64},
        "meta": {"class_names": ["办公室","公园","街道","商场","厨房","卧室","图书馆","体育馆"]}
    }).encode()

    req = Request(f"{BASE_URL}/infer", data=data, headers={"Content-Type": "application/json"})
    start = time.time()
    r = urlopen(req, timeout=120)
    elapsed = time.time() - start
    resp = r.read().decode()
    ok = '"ok":true' in resp
    log(f"  分类模型: {'OK' if ok else 'FAIL'} ({elapsed:.0f}s)")
    return ok


def warmup_detect():
    """预热YOLO检测器"""
    log("预热检测模型(YOLOv8n)...")
    with open(SAMPLE_DIR / "detect l1.png", "rb") as f:
        b64 = base64.b64encode(f.read()).decode()

    data = json.dumps({
        "request_id": "warmup-detect",
        "session_id": "s",
        "task_type": "detect",
        "image": {"format": "base64", "data": b64},
        "meta": {"coord_mode": "pixel", "class_names": ["人","汽车","自行车","手机","水杯","笔记本电脑","台灯","沙发","狗"]}
    }).encode()

    req = Request(f"{BASE_URL}/infer", data=data, headers={"Content-Type": "application/json"})
    start = time.time()
    r = urlopen(req, timeout=120)
    elapsed = time.time() - start
    resp = json.loads(r.read())
    if not resp.get("ok", False):
        log(f"  检测模型: FAIL ({resp.get('message', '未知错误')})")
        return False
    count = len(resp.get("result", {}).get("targets", []))
    log(f"  检测模型: 检测到{count}个目标 ({elapsed:.0f}s)")
    return True


def warmup_ocr():
    """预热PaddleOCR"""
    log("预热OCR模型(PaddleOCR)...")
    img = Image.new("RGB", (400, 200), "white")
    from PIL import ImageDraw
    draw = ImageDraw.Draw(img)
    draw.text((30, 80), "电压220V", fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()

    data = json.dumps({
        "request_id": "warmup-ocr",
        "session_id": "s",
        "task_type": "ocr",
        "image": {"format": "base64", "data": b64},
        "meta": {"language_hint": "zh"}
    }).encode()

    req = Request(f"{BASE_URL}/infer", data=data, headers={"Content-Type": "application/json"})
    start = time.time()
    r = urlopen(req, timeout=180)  # OCR首次加载需更长时间
    elapsed = time.time() - start
    resp = r.read().decode()
    log(f"  OCR模型: OK ({elapsed:.0f}s)")
    return True


def quick_verify():
    """快速验证三种题型"""
    log("快速验证...")
    results = {}

    # classify
    r = urlopen(f"{BASE_URL}/health")
    h = json.loads(r.read())
    results["health"] = h.get("status") == "ok"

    # 三种题型都测一次
    for task in ["classify", "detect", "ocr"]:
        try:
            img = Image.new("RGB", (224, 224), color=(100, 150, 100))
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            b64 = base64.b64encode(buf.getvalue()).decode()

            meta = {}
            if task == "classify":
                meta = {"class_names": ["办公室","公园","街道","商场","厨房","卧室","图书馆","体育馆"]}
            elif task == "detect":
                meta = {"coord_mode": "pixel", "class_names": ["人","汽车","自行车","手机","水杯","笔记本电脑","台灯","沙发","狗"]}
            elif task == "ocr":
                meta = {"language_hint": "zh"}

            data = json.dumps({
                "request_id": f"verify-{task}",
                "session_id": "s",
                "task_type": task,
                "image": {"format": "base64", "data": b64},
                "meta": meta
            }).encode()

            req = Request(f"{BASE_URL}/infer", data=data, headers={"Content-Type": "application/json"})
            r = urlopen(req, timeout=30)
            resp = json.loads(r.read())
            results[task] = resp.get("ok", False)
        except Exception as e:
            results[task] = False
            log(f"  {task}: 异常 - {e}")

    return results


def main():
    print("=" * 50)
    print("  汪汪队 算法服务 一键预热")
    print(f"  时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 50)

    if DETECT_WEIGHT_PATH.exists():
        size_mb = DETECT_WEIGHT_PATH.stat().st_size / (1024 * 1024)
        log(f"已发现检测权重: {DETECT_WEIGHT_PATH.name} ({size_mb:.1f} MB)")
    else:
        log(f"[WARN] 未发现检测权重: {DETECT_WEIGHT_PATH}")
        log("[WARN] detect 将不会出现在 /health.supported_tasks 中")

    if not start_service():
        return 1

    # 预热三个模型（首次需下载/加载，耗时较长）
    warmup_classify()
    warmup_detect()
    warmup_ocr()

    # 快速验证
    log("全部预热完成，验证中...")
    results = quick_verify()

    print("\n" + "=" * 50)
    print("  验证结果:")
    for task, ok in results.items():
        mark = "[OK]" if ok else "[FAIL]"
        print(f"    {task}: {mark}")
    print("=" * 50)

    if all(results.values()):
        print("\n  所有模型就绪！可以开始比赛了！")
        print(f"  网关地址: {BASE_URL}")
    else:
        print("\n  [WARN] 部分模型未就绪，请检查")

    return 0


if __name__ == "__main__":
    sys.exit(main())
