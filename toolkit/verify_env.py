"""只读环境检查：依赖、窗口、截图尺寸、视觉/OCR 干分析；不发送任何鼠标键盘事件。"""
from __future__ import annotations
import importlib.util
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
for extra in (ROOT / "00_总控台" / "contracts", ROOT / "00_总控台" / "integration", ROOT / "02_决策控制", ROOT / "03_安全护栏"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))
missing = [m for m in ("numpy", "cv2", "PIL", "mss") if importlib.util.find_spec(m) is None]
print("依赖:", "缺失 " + ", ".join(missing) if missing else "核心依赖齐全", "(真实点击还需 pyautogui:", "有" if importlib.util.find_spec("pyautogui") else "无", ")")
if missing:
    raise SystemExit(2)
import capture
import quick_vision as vision
import score_ocr
win = capture.find_game_window()
if win is None:
    print("未找到标题为“跳一跳”的可见窗口。请先在微信电脑版打开跳一跳。")
    raise SystemExit(3)
d = capture.describe_window(win.hwnd)
print("窗口:", d)
if d.client_size != (662, 1245):
    print("警告: 已验证客户区为 (662,1245)，当前尺寸不同；请勿直接实跳，先验证视觉与 OCR。")
frame = capture.capture_window(d)
res = vision.analyze_frame(frame)
print("视觉只读分析: phase=%s confidence=%.2f piece=%s target=%s reasons=%s" % (res.phase.value, res.phase_confidence, res.piece, res.target, res.reasons))
try:
    print("得分 OCR:", score_ocr.read_score(frame))
except Exception as exc:
    print("得分 OCR 异常:", type(exc).__name__, exc)
print("只读检查完成，未发送任何鼠标事件。")
