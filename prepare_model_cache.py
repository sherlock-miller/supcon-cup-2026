"""
Prepare local model caches before platform testing.

This script downloads CLIP and EasyOCR resources into algo_service/.runtime so
the service does not need to access HuggingFace/EasyOCR or user cache folders
during a timed platform run.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent
SERVICE_DIR = ROOT_DIR / "algo_service"


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}")
    sys.stdout.flush()


def configure_runtime() -> None:
    sys.path.insert(0, str(SERVICE_DIR))
    from config import (
        EASYOCR_MODEL_DIR,
        EASYOCR_USER_NETWORK_DIR,
        HF_HUB_CACHE_DIR,
        HF_HOME_DIR,
        TRANSFORMERS_CACHE_DIR,
        ensure_runtime_dirs,
    )

    ensure_runtime_dirs()
    os.environ["ALGO_ALLOW_MODEL_DOWNLOAD"] = "1"
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ["HF_HOME"] = HF_HOME_DIR
    os.environ["HF_HUB_CACHE"] = HF_HUB_CACHE_DIR
    os.environ["TRANSFORMERS_CACHE"] = TRANSFORMERS_CACHE_DIR
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    os.environ["PYTHONUTF8"] = "1"
    os.environ["PYTHONIOENCODING"] = "utf-8"

    # The preparation step must be online-capable even if the service runtime
    # normally runs in offline/local-files-only mode.
    os.environ.pop("HF_HUB_OFFLINE", None)
    os.environ.pop("TRANSFORMERS_OFFLINE", None)

    Path(EASYOCR_MODEL_DIR).mkdir(parents=True, exist_ok=True)
    Path(EASYOCR_USER_NETWORK_DIR).mkdir(parents=True, exist_ok=True)


def prepare_clip() -> bool:
    from config import CLASSIFY_LABELS, HF_HUB_CACHE_DIR
    from models.classifier import CLIPClassifier
    from PIL import Image

    log(f"Preparing CLIP cache under {HF_HUB_CACHE_DIR}")
    classifier = CLIPClassifier()
    if not classifier.available or classifier.model is None:
        log(f"ERROR: CLIP is not ready: {classifier.status_message}")
        return False

    result = classifier.predict(Image.new("RGB", (224, 224), color=(128, 128, 128)))
    label = result.get("label")
    if label not in CLASSIFY_LABELS:
        log(f"ERROR: CLIP returned an invalid label: {result}")
        return False

    log(f"CLIP cache ready, smoke label={label}")
    return True


def prepare_easyocr() -> bool:
    from config import EASYOCR_MODEL_DIR, EASYOCR_USER_NETWORK_DIR

    log(f"Preparing EasyOCR cache under {EASYOCR_MODEL_DIR}")
    import easyocr

    reader = easyocr.Reader(
        ["ch_sim", "en"],
        gpu=False,
        model_storage_directory=EASYOCR_MODEL_DIR,
        user_network_directory=EASYOCR_USER_NETWORK_DIR,
        download_enabled=True,
    )
    if reader is None:
        log("ERROR: EasyOCR reader initialization failed")
        return False

    log("EasyOCR cache ready")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare local model caches")
    parser.add_argument("--skip-clip", action="store_true", help="Skip CLIP")
    parser.add_argument("--skip-ocr", action="store_true", help="Skip EasyOCR")
    args = parser.parse_args()

    configure_runtime()
    results = {}
    if not args.skip_clip:
        results["clip"] = prepare_clip()
    if not args.skip_ocr:
        results["easyocr"] = prepare_easyocr()

    if not results:
        log("No cache preparation task was selected")
        return 1

    log("Preparation result:")
    for name, ok in results.items():
        log(f"  {name}: {'OK' if ok else 'FAIL'}")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
