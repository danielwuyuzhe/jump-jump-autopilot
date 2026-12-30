"""本地得分数字 OCR：只读取窗口截图左上角游戏分数，使用项目自建的 0-9 模板。"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

_HERE = Path(__file__).resolve().parent
_ROOT = Path(os.environ.get("JUMP_APP_HOME") or _HERE.parents[1]).resolve()
_TEMPLATE_PATH = _ROOT / "90_数据与产物" / "digit_ocr" / "templates.npz"
_TEMPLATES: Optional[dict[str, list[np.ndarray]]] = None
_CACHE: dict[str, int] = {}


def _load_templates() -> dict[str, list[np.ndarray]]:
    global _TEMPLATES
    if _TEMPLATES is None:
        data = np.load(_TEMPLATE_PATH)
        _TEMPLATES = {k[1:]: [arr[i] for i in range(arr.shape[0])] for k in data.files if k.startswith("d") for arr in [data[k]]}
    return _TEMPLATES


def _extract_glyphs(frame_bgr: np.ndarray, threshold: int = 160) -> list[np.ndarray]:
    roi = frame_bgr[170:280, 40:450]
    if roi.size == 0:
        return []
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    mask = (gray < threshold).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    comps = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if h >= 40 and 15 <= w <= 60 and area >= 250:
            comps.append((x, (labels[y:y + h, x:x + w] == i).astype(np.uint8)))
    comps.sort(key=lambda item: item[0])
    return [g for _, g in comps]


def _feat(g: np.ndarray) -> np.ndarray:
    return cv2.resize(g.astype(np.float32), (24, 36), interpolation=cv2.INTER_AREA)


def read_score(frame_bgr: np.ndarray) -> Optional[int]:
    """读取画面左上角得分；看不到数字或字形不匹配时返回 None，绝不猜数。"""
    # 游戏窗口在不同电脑上可能被缩放到不同像素尺寸；统一映射到模板标定尺寸。
    h, w = frame_bgr.shape[:2]
    if (w, h) != (662, 1245):
        interp = cv2.INTER_AREA if (w > 662 or h > 1245) else cv2.INTER_CUBIC
        frame_bgr = cv2.resize(frame_bgr, (662, 1245), interpolation=interp)
    glyphs = _extract_glyphs(frame_bgr)
    if not glyphs:
        return None
    templates = _load_templates()
    digits = []
    worst = 0.0
    for g in glyphs:
        f = _feat(g)
        best_d = 9.0
        best_ch = ""
        for ch, arrs in templates.items():
            d = min(float(np.mean(np.abs(f - t))) for t in arrs)
            if d < best_d:
                best_d, best_ch = d, ch
        if best_d > 0.10 or not best_ch:
            return None
        digits.append(best_ch)
        worst = max(worst, best_d)
    if len(digits) > 4:
        return None
    try:
        value = int("".join(digits))
    except ValueError:
        return None
    _CACHE["last_worst"] = worst
    return value


if __name__ == "__main__":
    import sys
    for p in sys.argv[1:]:
        img = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)
        print(p, read_score(img))
