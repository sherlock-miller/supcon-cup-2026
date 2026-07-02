"""
中控杯 汪汪队 — 全模型基准测试
用官方示例图测试 classify / detect / ocr，并覆盖 detect 的 base64/url 链路。
"""
import base64
import json
import sys
import threading
import time
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

BASE_URL = "http://127.0.0.1:8000"
ROOT_DIR = Path(__file__).resolve().parent
SAMPLE_DIR = ROOT_DIR / "file_初赛图像识别示例图片_20260610114326" / "示例图片"

DETECT_CLASSES = ["人", "汽车", "自行车", "手机", "水杯", "笔记本电脑", "台灯", "沙发", "狗"]
DETECT_CASES = [
    ("detect l1.png", {"水杯": 1}),
    ("detect l2.png", {"狗": 1, "汽车": 1, "自行车": 1}),
    ("detect l3.png", {"手机": 1, "水杯": 1, "笔记本电脑": 1, "沙发": 1}),
]

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def infer(task_type, image_path, meta=None, image_format="base64", image_url=None):
    image_path = Path(image_path)
    if image_format == "base64":
        with open(image_path, "rb") as f:
            image_payload = {"format": "base64", "data": base64.b64encode(f.read()).decode()}
    elif image_format == "url" and image_url:
        image_payload = {"format": "url", "data": image_url}
    else:
        raise ValueError(f"不支持的图片格式: {image_format}")

    payload = {
        "request_id": f"bench-{task_type}-{image_format}",
        "session_id": "local-bench",
        "task_type": task_type,
        "image": image_payload,
        "meta": meta or {},
    }
    data = json.dumps(payload).encode("utf-8")
    req = Request(f"{BASE_URL}/infer", data=data, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=180) as resp:
        return json.loads(resp.read().decode("utf-8"))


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


def test_classify():
    print("\n" + "=" * 50)
    print("  场景分类 (CLIP)")
    print("=" * 50)
    meta = {"class_names": ["办公室", "公园", "街道", "商场", "厨房", "卧室", "图书馆", "体育馆"]}
    cases = [("classify l1.png", "办公室"), ("classify l2.png", "公园"), ("classify l3.png", "街道")]
    correct = 0
    for fname, gt in cases:
        resp = infer("classify", SAMPLE_DIR / fname, meta)
        pred = (resp.get("result") or {}).get("label")
        ok = resp.get("ok") and pred == gt
        correct += int(bool(ok))
        print(f"  {fname}: 预测={pred}, 真值={gt} -> {'[OK]' if ok else '[FAIL]'}")
    print(f"\n  分类准确率: {correct}/3")
    return correct == len(cases)


def _validate_targets(resp):
    if not resp.get("ok"):
        raise RuntimeError(f"infer failed: {resp.get('message')}")
    targets = (resp.get("result") or {}).get("targets")
    if not isinstance(targets, list):
        raise RuntimeError(f"detect result.targets 不是列表: {resp}")
    for target in targets:
        for key in ("label", "cx", "cy", "score"):
            if key not in target:
                raise RuntimeError(f"target 缺少字段 {key}: {target}")
    return targets


def _run_detect_suite(image_format, image_base_url=None):
    print(f"\n  [链路] {image_format}")
    meta = {"coord_mode": "pixel", "class_names": DETECT_CLASSES}
    total_hits = 0
    total_gt = 0
    for fname, gt_dict in DETECT_CASES:
        image_url = f"{image_base_url}/{quote(fname)}" if image_base_url else None
        resp = infer("detect", SAMPLE_DIR / fname, meta, image_format=image_format, image_url=image_url)
        targets = _validate_targets(resp)
        pred_counts = {}
        for target in targets:
            pred_counts[target["label"]] = pred_counts.get(target["label"], 0) + 1

        hits = 0
        details = []
        for cls, gt_count in gt_dict.items():
            pred_count = pred_counts.get(cls, 0)
            hits += min(gt_count, pred_count)
            details.append(f"{cls}:{pred_count}/{gt_count}")
        total_hits += hits
        total_gt += sum(gt_dict.values())
        print(f"  {fname}: 预测{len(targets)}个 -> {', '.join(details)} | 命中{hits}/{sum(gt_dict.values())}")
        for target in targets[:8]:
            print(f"    {target['label']} ({target['cx']:.0f},{target['cy']:.0f}) s={target['score']:.2f}")
        if any(pred_counts.get(cls, 0) < gt_count for cls, gt_count in gt_dict.items()):
            print(f"  [FAIL] {fname} 未检出核心类别: {gt_dict}")
            return False
    print(f"\n  {image_format} 检测命中率: {total_hits}/{total_gt} ({100 * total_hits / total_gt:.0f}%)")
    return True


def test_detect():
    print("\n" + "=" * 50)
    print("  目标检测 (YOLOv8n + 台灯启发式)")
    print("=" * 50)
    ok = _run_detect_suite("base64")
    with local_image_server(SAMPLE_DIR) as image_base_url:
        ok = _run_detect_suite("url", image_base_url=image_base_url) and ok
    return ok


def test_ocr():
    print("\n" + "=" * 50)
    print("  文字识别 (EasyOCR)")
    print("=" * 50)
    all_ok = True
    cases = [("ocr l1.png", "电压220V"), ("ocr l2.png", "KF-26GW 800W 2024.03"), ("ocr l3.png", "压力1.6MPa")]
    for fname, gt in cases:
        resp = infer("ocr", SAMPLE_DIR / fname)
        text = (resp.get("result") or {}).get("text", "")
        keywords = gt.split()
        matched = sum(1 for kw in keywords if kw.lower() in text.lower())
        ok = bool(resp.get("ok")) and matched == len(keywords)
        all_ok = all_ok and ok
        print(f"  {fname}: 识别=\"{text}\" | 真值=\"{gt}\" | 匹配={matched}/{len(keywords)} -> {'[OK]' if ok else '[FAIL]'}")
    return all_ok


def main():
    print("=" * 50)
    print("  汪汪队 全模型基准测试")
    print(f"  时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 50)
    if not SAMPLE_DIR.exists():
        print(f"  未找到示例图片目录: {SAMPLE_DIR}")
        return 1

    try:
        with urlopen(f"{BASE_URL}/health", timeout=10) as resp:
            health = json.loads(resp.read().decode("utf-8"))
        print("  服务在线:", json.dumps(health, ensure_ascii=False)[:240])
    except Exception as e:
        print(f"  服务离线: {e}")
        return 1

    results = {
        "classify": test_classify(),
        "detect": test_detect(),
        "ocr": test_ocr(),
    }
    print("\n  基准测试完成!")
    for task, ok in results.items():
        print(f"  {task}: {'[OK]' if ok else '[FAIL]'}")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
