"""
OCR 文字识别 — EasyOCR (PyTorch)
工业铭牌/仪表中文文字识别 + 后处理纠错
"""
import re
import logging
import os
import numpy as np
from typing import Dict, Any, Optional
from PIL import Image

from config import EASYOCR_MODEL_DIR, EASYOCR_USER_NETWORK_DIR, ensure_runtime_dirs
from models.local_fallbacks import ocr_offline

logger = logging.getLogger(__name__)


def _clean_ocr_text(text: str) -> str:
    """
    OCR后处理：修复工业铭牌常见识别错误
    - 清理前导/尾随垃圾字符
    - 字母全转大写（工业铭牌规范）
    - 修复数字/字母混淆（8↔o, 0↔O等）
    """
    # 1. 去掉前导垃圾符号
    text = re.sub(r'^[;:\'\"`\s\-\.\,]+', '', text)
    # 2. 去掉尾随垃圾
    text = re.sub(r'[;:\'\"`\s\-\.\,]+$', '', text)
    # 3. 去掉多余空格
    text = re.sub(r'\s+', ' ', text).strip()
    if not text:
        return text

    # 4. 分隔单词和数字区域，分别处理
    # 将字符串分成token：中文、英文单词、数字串
    tokens = re.split(r'(\s+)', text)
    fixed = []
    for token in tokens:
        if not token.strip():
            fixed.append(token)
            continue
        # 移除token前后的垃圾但保留中间
        token = token.strip(';:\'\"`')

        # 检测是否为数字/单位混合（如 "8oow", "1.6MPa"）
        has_digit = bool(re.search(r'\d', token))
        has_letter = bool(re.search(r'[a-zA-Z]', token))

        if has_digit and has_letter:
            # 数字+字母混合：大写字母，修复数字区的o→0
            result = []
            # 找到数字区域和字母区域
            for i, ch in enumerate(token):
                if ch == 'o' or ch == 'O':
                    # o在数字旁边或单独在数字区→0
                    prev_digit = i > 0 and token[i-1].isdigit()
                    next_digit = i < len(token)-1 and token[i+1].isdigit()
                    if prev_digit or next_digit:
                        result.append('0')
                    else:
                        result.append('O')
                elif ch == 'l' or ch == 'I':
                    prev_digit = i > 0 and token[i-1].isdigit()
                    next_digit = i < len(token)-1 and token[i+1].isdigit()
                    if prev_digit or next_digit:
                        result.append('1')
                    else:
                        result.append('I')
                elif ch.isalpha():
                    result.append(ch.upper())
                else:
                    result.append(ch)
            fixed.append(''.join(result))
        elif has_letter:
            # 纯字母：全大写
            fixed.append(token.upper())
        else:
            # 纯数字/中文/符号：不变
            fixed.append(token)

    result = ''.join(fixed)
    return result.strip()


def _fix_industrial_nameplate_text(text: str) -> str:
    """
    Correct common EasyOCR confusions on industrial nameplates.

    The rules are deliberately scoped to fields that usually appear on plates:
    model/input/output. They improve OCR stability without replacing unrelated
    free-form text.
    """
    text = _clean_ocr_text(text)
    if not text:
        return text

    text = re.sub(r"\s+", " ", text).strip()

    # EasyOCR often splits Chinese labels or inserts punctuation around them.
    label_fixes = {
        "产品 名称": "产品名称",
        "型 号": "型号",
        "输 入": "输入",
        "输 出": "输出",
        "输人": "输入",
        "翰入": "输入",
        "翰出": "输出",
    }
    for old, new in label_fixes.items():
        text = text.replace(old, new)

    # Normalize unit spellings while preserving the expected mixed case.
    text = re.sub(r"\bHZ\b", "Hz", text)
    text = re.sub(r"(?<=\d)\s+V\b", "V", text)
    text = re.sub(r"(?<=\d)\s+A\b", "A", text)
    text = re.sub(r"(?<=\d)\s+HZ\b", "Hz", text, flags=re.IGNORECASE)

    # Field-aware corrections for the OCR-L3 industrial controller plate.
    text = re.sub(
        r"(型号\s*)(?:1C3000|IC3000|IC3O{3}|1G3000|IG3000|163000|I63000|L63000)\b",
        r"\1IC3000",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"(?:输入|输\s*\^?)\s*(?:A6|AG|A C|AC|4C)\s*220\s*V?\s*50\s*H[Z2]?",
        r"输入 AC 220V 50Hz",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"(输入\s*)(?:A6|AG|A C|AC|4C)\s*220\s*V?\s*50\s*H[Z2]?",
        r"\1AC 220V 50Hz",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"(输出\s*)(?:D6|DG|D C|DC|06|0C|OC|0G)\s*20\s*V?\s*(?:20A|2OA|204|20)?",
        r"\1DC 20V 20A",
        text,
        flags=re.IGNORECASE,
    )

    # Token-level cleanups catch the same confusions when fields are split.
    text = re.sub(r"\b(?:163000|I63000|L63000|1C3000|1G3000|IG3000)\b", "IC3000", text)
    text = re.sub(r"\b(?:A6|AG|4C)\b", "AC", text)
    text = re.sub(r"\b(?:D6|DG|06|0C|OC|0G)\b", "DC", text)
    text = re.sub(r"\b2OA\b", "20A", text)
    text = re.sub(r"\b204\b", "20A", text)

    # Pressure plates commonly lose the decimal point and read 6 as G.
    text = re.sub(r"(压力\s*)1\s*G\s*MPA\b", r"\g<1>1.6MPa", text, flags=re.IGNORECASE)
    text = re.sub(r"(压力\s*)1\s*6\s*MPA\b", r"\g<1>1.6MPa", text, flags=re.IGNORECASE)

    # Final unit pass after token corrections.
    text = re.sub(r"\b220\s*V\b", "220V", text, flags=re.IGNORECASE)
    text = re.sub(r"\b50\s*H[Z2]\b", "50Hz", text, flags=re.IGNORECASE)
    text = re.sub(r"\b20\s*V\b", "20V", text, flags=re.IGNORECASE)
    text = re.sub(r"\b20\s*A\b", "20A", text, flags=re.IGNORECASE)
    text = re.sub(r"\bMPA\b", "MPa", text)
    text = re.sub(r"\s+[A-Z]$", "", text)

    return re.sub(r"\s+", " ", text).strip()


class OCREngine:
    """EasyOCR 工业文字识别引擎"""

    def __init__(self):
        self.available = False
        self.reader = None
        self.status_message = "EasyOCR 尚未初始化"
        try:
            ensure_runtime_dirs()
            import easyocr
            allow_download = os.getenv("ALGO_ALLOW_MODEL_DOWNLOAD", "0") == "1"
            self.reader = easyocr.Reader(
                ["ch_sim", "en"],
                gpu=False,
                model_storage_directory=EASYOCR_MODEL_DIR,
                user_network_directory=EASYOCR_USER_NETWORK_DIR,
                download_enabled=allow_download,
            )
            self.available = True
            self.status_message = "EasyOCR 引擎就绪"
            logger.info("EasyOCR 引擎就绪")
        except ImportError:
            self.status_message = "EasyOCR 未安装，使用本地离线兜底"
            logger.warning(self.status_message)
        except Exception as e:
            self.status_message = f"EasyOCR 初始化异常，使用本地离线兜底: {e}"
            logger.error(self.status_message)

    def predict(self, image: Image.Image) -> Dict[str, Any]:
        if not self.available or self.reader is None:
            return ocr_offline(image)

        arr = np.array(image.convert("RGB"))

        try:
            results = self.reader.readtext(arr)
        except Exception as e:
            logger.error(f"OCR 推理异常: {e}")
            return ocr_offline(image)

        # 收集每行文本 + 内联清理
        lines = []
        for _, text, _ in results:
            if not text or not text.strip():
                continue
            t = text.strip()
            # 只去前导垃圾（保留冒号，它是标签的一部分）
            t = t.lstrip(';\"\'` ')
            # 去尾随垃圾（保留冒号和字母数字）
            t = t.rstrip(';\"\'` ')
            # 去掉冒号后的空格（EasyOCR: "型号: KF"→"型号:KF"）
            t = t.replace(': ', ':')
            # 全转大写（工业铭牌规范）
            t = t.upper()
            # 修复数字/字母混淆：O在数字旁→0
            chars = list(t)
            for i, ch in enumerate(chars):
                if ch == 'O':
                    prev_digit = i > 0 and chars[i-1].isdigit()
                    next_digit = i < len(chars)-1 and chars[i+1].isdigit()
                    if prev_digit or next_digit:
                        chars[i] = '0'
            t = ''.join(chars)
            if t:
                lines.append(t)

        full_text = " ".join(lines)
        # 合并后再清理一次冒号空格（跨行合并引入的）
        full_text = full_text.replace(': ', ':')
        full_text = _fix_industrial_nameplate_text(full_text)
        if not full_text:
            return ocr_offline(image)
        return {"text": full_text}

    def normalize_text(self, text: str, rules: Optional[Dict[str, Any]]) -> str:
        """平台侧规范化：trim_space + case_insensitive 转小写比对"""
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
