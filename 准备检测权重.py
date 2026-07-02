"""
中控杯 汪汪队 — 检测权重准备脚本
================================
赛前手动下载 detect_yolov8n.pt 到 algo_service/weights/。

用法:
  python 准备检测权重.py
"""
from pathlib import Path
import shutil
import sys
import tempfile
from urllib.request import Request, urlopen

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR / "algo_service"))

from config import DETECT_MODEL_PATH, DETECT_MODEL_URL  # noqa: E402


def main() -> int:
    target_path = Path(DETECT_MODEL_PATH)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    if target_path.exists():
        size_mb = target_path.stat().st_size / (1024 * 1024)
        print(f"[OK] 检测权重已存在: {target_path} ({size_mb:.1f} MB)")
        return 0

    print(f"[下载] {DETECT_MODEL_URL}")
    print(f"[保存] {target_path}")

    req = Request(
        DETECT_MODEL_URL,
        headers={"User-Agent": "Mozilla/5.0"},
    )
    tmp_path = None

    try:
        with urlopen(req, timeout=120) as resp:
            with tempfile.NamedTemporaryFile(
                delete=False,
                dir=target_path.parent,
                suffix=".part",
            ) as tmp_file:
                shutil.copyfileobj(resp, tmp_file)
                tmp_path = Path(tmp_file.name)
        tmp_path.replace(target_path)
    except Exception as e:
        if tmp_path and tmp_path.exists():
            tmp_path.unlink()
        print(f"[FAIL] 下载失败: {type(e).__name__}: {e}")
        return 1

    size_mb = target_path.stat().st_size / (1024 * 1024)
    print(f"[OK] 检测权重已就绪: {target_path} ({size_mb:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
