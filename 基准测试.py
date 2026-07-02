"""
中控杯 汪汪队 — 全模型基准测试
用官方9张示例图测试 classify / detect / ocr
"""
import base64
import json
import time
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.request import urlopen, Request

ROOT_DIR = Path(__file__).resolve().parent
BASE_URL = "http://127.0.0.1:8000"
SAMPLE_DIR = ROOT_DIR / "file_初赛图像识别示例图片_20260610114326" / "示例图片"

# 从之前的豆包视觉分析中得到的标注真值
GROUND_TRUTH = {
    "classify l1.png": "办公室",
    "classify l2.png": "公园",
    "classify l3.png": "街道",
    "detect l1.png": {"水杯": 1},
    "detect l2.png": {"狗": 1, "汽车": 3, "自行车": 1},
    "detect l3.png": {"台灯": 3, "手机": 2, "水杯": 1, "笔记本电脑": 1, "沙发": 1},
    "ocr l1.png": "电压220V",
    "ocr l2.png": "KF-26GW 800W 2024.03",
    "ocr l3.png": "压力1.6MPa",
}


def infer(task_type, image_payload, meta=None):
    """调用 /infer 接口"""
    payload = {
        "request_id": "bench",
        "session_id": "s",
        "task_type": task_type,
        "image": image_payload,
        "meta": meta or {},
    }
    data = json.dumps(payload).encode()
    req = Request(f"{BASE_URL}/infer", data=data, headers={"Content-Type": "application/json"})
    r = urlopen(req, timeout=120)
    return json.loads(r.read())


def make_base64_payload(image_path: Path) -> dict:
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    return {"format": "base64", "data": b64}


def make_url_payload(image_path: Path, base_url: str) -> dict:
    return {"format": "url", "data": f"{base_url}/{image_path.name}"}


@contextmanager
def local_sample_server(sample_dir: Path):
    try:
        handler = partial(SimpleHTTPRequestHandler, directory=str(sample_dir))
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    except PermissionError:
        yield None
        return

    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


def test_classify():
    """测试3张分类图片"""
    print("\n" + "=" * 50)
    print("  场景分类 (CLIP)")
    print("=" * 50)
    correct = 0
    meta = {"class_names": ["办公室","公园","街道","商场","厨房","卧室","图书馆","体育馆"]}

    for fname, gt in [("classify l1.png", "办公室"), ("classify l2.png", "公园"), ("classify l3.png", "街道")]:
        path = SAMPLE_DIR / fname
        resp = infer("classify", make_base64_payload(path), meta)
        pred = resp["result"]["label"]
        ok = pred == gt
        if ok: correct += 1
        print(f"  {fname}: 预测={pred}, 真值={gt} → {'[OK]' if ok else '[FAIL]'}")
        # 也显示top3概率
        if "all_scores" in resp.get("result",{}):
            scores = resp["result"]["all_scores"]
            top3 = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:3]
            print(f"    Top3: {', '.join(f'{l}:{s:.2f}' for l,s in top3)}")

    print(f"\n  分类准确率: {correct}/3")
    return correct


def test_detect():
    """测试3张检测图片（base64 + url 双链路）"""
    print("\n" + "=" * 50)
    print("  目标检测 (YOLOv8n + 台灯启发式, base64/url)")
    print("=" * 50)
    meta = {"coord_mode": "pixel", "class_names": ["人","汽车","自行车","手机","水杯","笔记本电脑","台灯","沙发","狗"]}

    with local_sample_server(SAMPLE_DIR) as sample_base_url:
        for input_mode in ("base64", "url"):
            total_hits = 0
            total_gt = 0
            print(f"\n  输入链路: {input_mode}")

            for fname, gt_dict in [
                ("detect l1.png", {"水杯": 1}),
                ("detect l2.png", {"狗": 1, "汽车": 3, "自行车": 1}),
                ("detect l3.png", {"台灯": 3, "手机": 2, "水杯": 1, "笔记本电脑": 1, "沙发": 1}),
            ]:
                path = SAMPLE_DIR / fname
                if input_mode == "base64":
                    image_payload = make_base64_payload(path)
                else:
                    if sample_base_url is None:
                        image_payload = {"format": "url", "data": path.resolve().as_uri()}
                    else:
                        image_payload = make_url_payload(path, sample_base_url)

                resp = infer("detect", image_payload, meta)
                if not resp.get("ok", False):
                    print(f"  {fname}: [FAIL] {resp.get('message', '未知错误')}")
                    continue

                targets = resp["result"]["targets"]

                pred_counts = {}
                for t in targets:
                    label = t["label"]
                    pred_counts[label] = pred_counts.get(label, 0) + 1

                gt_total = sum(gt_dict.values())
                hits = 0
                details = []
                for cls, gt_cnt in gt_dict.items():
                    pred_cnt = pred_counts.get(cls, 0)
                    matched = min(gt_cnt, pred_cnt)
                    hits += matched
                    details.append(f"{cls}:{pred_cnt}/{gt_cnt}")
                total_hits += hits
                total_gt += gt_total

                print(f"  {fname}: 预测{len(targets)}个 → {', '.join(details)} | 命中{hits}/{gt_total}")
                for t in targets[:5]:
                    print(f"    {t['label']} ({t['cx']:.0f},{t['cy']:.0f}) s={t['score']:.2f}")

            if total_gt > 0:
                print(f"\n  {input_mode} 检测命中率: {total_hits}/{total_gt} ({100*total_hits/total_gt:.0f}%)")


def test_ocr():
    """测试3张OCR图片"""
    print("\n" + "=" * 50)
    print("  文字识别 (PaddleOCR)")
    print("=" * 50)

    for fname, gt in [("ocr l1.png", "电压220V"), ("ocr l2.png", "KF-26GW 800W 2024.03"), ("ocr l3.png", "压力1.6MPa")]:
        path = SAMPLE_DIR / fname
        resp = infer("ocr", make_base64_payload(path))
        text = resp["result"]["text"]
        # 检查GT关键字是否在识别结果中
        keywords = gt.split()
        matched = sum(1 for kw in keywords if kw.lower() in text.lower())
        ok = matched > 0

        print(f"  {fname}:")
        print(f"    识别: \"{text}\"")
        print(f"    真值: \"{gt}\"")
        print(f"    匹配: {matched}/{len(keywords)} → {'[OK]' if ok else '[FAIL]'}")

    print("")


def main():
    print("=" * 50)
    print("  汪汪队 全模型基准测试")
    print(f"  时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 50)

    # 确认服务在线
    try:
        r = urlopen(f"{BASE_URL}/health")
        print("  服务在线:", r.read().decode()[:80])
    except Exception as e:
        print(f"  服务离线: {e}")
        return 1

    test_classify()
    test_detect()
    test_ocr()

    print("\n  基准测试完成!")


if __name__ == "__main__":
    main()
