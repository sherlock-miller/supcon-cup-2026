"""
OCR 文字识别 — EasyOCR (PyTorch)
工业铭牌/仪表中文文字识别
"""
import re
import logging
import numpy as np
from typing import Dict, Any, Optional
from PIL import Image

logger = logging.getLogger(__name__)


class OCREngine:
    """EasyOCR 工业文字识别引擎"""

    def __init__(self):
        self.available = False
        self.reader = None
        try:
            import easyocr
            self.reader = easyocr.Reader(["ch_sim", "en"], gpu=False)
            self.available = True
            logger.info("EasyOCR 引擎就绪")
        except ImportError:
            logger.warning("EasyOCR 未安装")
        except Exception as e:
            logger.error(f"EasyOCR 初始化异常: {e}")

    def predict(self, image: Image.Image) -> Dict[str, Any]:
        if not self.available or self.reader is None:
            return {"text": ""}

        # Convert PIL to numpy (EasyOCR handles its own preprocessing)
        arr = np.array(image.convert("RGB"))

        try:
            results = self.reader.readtext(arr)
        except Exception as e:
            logger.error(f"OCR 推理异常: {e}")
            return {"text": ""}

        lines = [text.strip() for (_, text, _) in results if text and text.strip()]
        full_text = " ".join(lines)
        return {"text": full_text}

    def normalize_text(self, text: str, rules: Optional[Dict[str, Any]]) -> str:
        if not rules:
            return text
        result = text
        if rules.get("trim_space", False):
            result = result.strip()
        if rules.get("case_insensitive", False):
            result = result.lower()
        result = re.sub(r"\s+", " ", result)
        return result


_ocr_engine: Optional[OCREngine] = None


def get_ocr_engine() -> OCREngine:
    global _ocr_engine
    if _ocr_engine is None:
        _ocr_engine = OCREngine()
    return _ocr_engine
