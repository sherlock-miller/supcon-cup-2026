"""
中控杯 汪汪队 — 全模型基准测试
用官方9张示例图测试CLIP/YOLO/PaddleOCR
"""
import json, base64, time, sys
from urllib.request import urlopen, Request
from PIL import Image

BASE_URL = "http://127.0.0.1:8000"
SAMPLE_DIR = r"E:\claude code\中控杯\sample_images\示例图片"

# 从之前的豆包视觉分析中得到的标注真值
GROUND_TRUTH = {
    "classify l1.png": "办公室",
    "classify l2.png": "公园",
    "classify l3.png": "街道",
    "detect l1.png": {"水杯": 1},
    "detect l2.png": {"狗": 1, "汽车": 2, "自行车": 1},
    "detect l3.png": {"台灯": 3, "手机": 2, "水杯": 1, "笔记本电脑": 1, "沙发": 2},
    "ocr l1.png": "电压220V",
    "ocr l2.png": "KF-26GW 800W 2024.03",
    "ocr l3.png": "压力1.6MPa",
}


def infer(task_type, image_path, meta=None):
    """调用 /infer 接口"""
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()

    payload = {
        "request_id": "bench",
        "session_id": "s",
        "task_type": task_type,
        "image": {"format": "base64", "data": b64},
        "meta": meta or {},
    }
    data = json.dumps(payload).encode()
    req = Request(f"{BASE_URL}/infer", data=data, headers={"Content-Type": "application/json"})
    r = urlopen(req, timeout=120)
    return json.loads(r.read())


def test_classify():
    """测试3张分类图片"""
    print("\n" + "=" * 50)
    print("  场景分类 (CLIP)")
    print("=" * 50)
    correct = 0
    meta = {"class_names": ["办公室","公园","街道","商场","厨房","卧室","图书馆","体育馆"]}

    for fname, gt in [("classify l1.png", "办公室"), ("classify l2.png", "公园"), ("classify l3.png", "街道")]:
        path = f"{SAMPLE_DIR}/{fname}"
        resp = infer("classify", path, meta)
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
    """测试3张检测图片"""
    print("\n" + "=" * 50)
    print("  目标检测 (YOLOv8n + 台灯启发式)")
    print("=" * 50)
    meta = {"coord_mode": "pixel", "class_names": ["人","汽车","自行车","手机","水杯","笔记本电脑","台灯","沙发","狗"]}

    total_hits = 0
    total_gt = 0

    for fname, gt_dict in [("detect l1.png", {"水杯": 1}), ("detect l2.png", {"狗": 1, "汽车": 2, "自行车": 1}), ("detect l3.png", {"台灯": 3, "手机": 2, "水杯": 1, "笔记本电脑": 1, "沙发": 2})]:
        path = f"{SAMPLE_DIR}/{fname}"
        resp = infer("detect", path, meta)
        targets = resp["result"]["targets"]

        # 统计预测的各类数量
        pred_counts = {}
        for t in targets:
            label = t["label"]
            pred_counts[label] = pred_counts.get(label, 0) + 1

        # 比对各分类的命中数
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

    print(f"\n  检测命中率: {total_hits}/{total_gt} ({100*total_hits/total_gt:.0f}%)")
    return total_hits, total_gt


def test_ocr():
    """测试3张OCR图片"""
    print("\n" + "=" * 50)
    print("  文字识别 (PaddleOCR)")
    print("=" * 50)

    for fname, gt in [("ocr l1.png", "电压220V"), ("ocr l2.png", "KF-26GW 800W 2024.03"), ("ocr l3.png", "压力1.6MPa")]:
        path = f"{SAMPLE_DIR}/{fname}"
        resp = infer("ocr", path)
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
