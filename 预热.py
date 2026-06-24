"""
中控杯 汪汪队 — 一键预热脚本
============================
明早开赛前运行此脚本:
  1. 启动算法服务
  2. 预热 CLIP + YOLO + OCR 三个模型
  3. 验证所有接口正确响应

用法: python 预热.py
"""
import subprocess
import time
import json
import base64
import io
import sys
from urllib.request import urlopen, Request
from PIL import Image

SERVICE_DIR = r"E:\claude code\中控杯\algo_service"
SAMPLE_DIR = r"E:\claude code\中控杯\sample_images\示例图片"
PORT = 8000
BASE_URL = f"http://127.0.0.1:{PORT}"


def run(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}")
    sys.stdout.flush()


def kill_old_service():
    """停止旧服务"""
    r = run("netstat -ano | findstr :8000 | findstr LISTENING")
    killed = False
    for line in r.stdout.strip().split("\n"):
        parts = line.split()
        if len(parts) >= 5:
            pid = parts[-1]
            run(f"taskkill /F /PID {pid}")
            killed = True
    if killed:
        log("已停止旧服务进程")
        time.sleep(2)


def start_service():
    """启动算法服务"""
    log("启动算法服务...")
    env = {"HF_ENDPOINT": "https://hf-mirror.com"}
    logfile = open(os.path.join(SERVICE_DIR, "server.log"), "w")
    subprocess.Popen(
        ["C:/Users/86193/anaconda3/python.exe", "-B", "app.py"],
        cwd=SERVICE_DIR,
        env={**__import__("os").environ, **env},
        stdout=logfile,
        stderr=logfile,
    )
    # 等待服务就绪
    for _ in range(20):
        try:
            urlopen(f"{BASE_URL}/health", timeout=2)
            log("服务已就绪")
            return True
        except Exception:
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
    with open(f"{SAMPLE_DIR}/detect l1.png", "rb") as f:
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
    resp = r.read().decode()
    count = resp.count('"label"')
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

    kill_old_service()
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
