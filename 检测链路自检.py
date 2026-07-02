"""
Detect 链路自检

默认检查 http://127.0.0.1:8000，也可用 --base-url 指向网关地址。
"""
import argparse
import base64
import json
import threading
import time
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

ROOT_DIR = Path(__file__).resolve().parent
SAMPLE_DIR = ROOT_DIR / "file_初赛图像识别示例图片_20260610114326" / "示例图片"
DETECT_CLASSES = ["人", "汽车", "自行车", "手机", "水杯", "笔记本电脑", "台灯", "沙发", "狗"]
CASES = ["detect l1.png", "detect l2.png", "detect l3.png"]


@contextmanager
def local_image_server(directory: Path):
    handler = partial(SimpleHTTPRequestHandler, directory=str(directory))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


def http_json(url, timeout=30):
    with urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def infer(base_url, image_payload, request_id):
    payload = {
        "request_id": request_id,
        "session_id": "detect-selfcheck",
        "task_type": "detect",
        "image": image_payload,
        "meta": {"coord_mode": "pixel", "class_names": DETECT_CLASSES},
    }
    data = json.dumps(payload).encode("utf-8")
    req = Request(f"{base_url.rstrip('/')}/infer", data=data, headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    with urlopen(req, timeout=180) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body, int((time.perf_counter() - started) * 1000)


def validate_detect_response(resp):
    if not resp.get("ok"):
        raise RuntimeError(f"detect 返回失败: {resp.get('message')}")
    targets = (resp.get("result") or {}).get("targets")
    if not isinstance(targets, list):
        raise RuntimeError(f"result.targets 不是列表: {resp}")
    for target in targets:
        for key in ("label", "cx", "cy", "score"):
            if key not in target:
                raise RuntimeError(f"target 缺少字段 {key}: {target}")
    return targets


def run_case(base_url, fname, image_payload, request_id):
    resp, elapsed = infer(base_url, image_payload, request_id)
    targets = validate_detect_response(resp)
    labels = [target["label"] for target in targets]
    print(f"{request_id}: {fname} -> {len(targets)} targets, {elapsed}ms, labels={labels}")
    for target in targets[:8]:
        print(f"  - {target['label']} ({target['cx']:.0f},{target['cy']:.0f}) s={target['score']:.2f}")
    return targets


def main():
    parser = argparse.ArgumentParser(description="检查 detect 网关/服务链路")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    base_url = args.base_url.rstrip("/")

    if not SAMPLE_DIR.exists():
        raise SystemExit(f"未找到示例图片目录: {SAMPLE_DIR}")

    health = http_json(f"{base_url}/health")
    print("health:", json.dumps(health, ensure_ascii=False))
    detect_ready = health.get("model_status", {}).get("detect_ready")
    if detect_ready is False:
        raise SystemExit(f"health 显示 detect 未就绪: {health.get('detect_status_message')}")

    try:
        http_json(f"{base_url}/openapi.json", timeout=10)
        print("openapi: OK")
    except Exception as e:
        print(f"openapi: SKIP ({type(e).__name__}: {e})")

    for fname in CASES:
        b64 = base64.b64encode((SAMPLE_DIR / fname).read_bytes()).decode()
        run_case(base_url, fname, {"format": "base64", "data": b64}, f"base64-{fname}")

    with local_image_server(SAMPLE_DIR) as image_base_url:
        for fname in CASES:
            run_case(base_url, fname, {"format": "url", "data": f"{image_base_url}/{quote(fname)}"}, f"url-{fname}")

    print("detect 链路自检通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
