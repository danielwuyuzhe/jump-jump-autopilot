"""S0 辅助：在游戏结算页点击游戏内的“再玩一局”按钮。

只识别绿色重玩图标并左键单击该按钮；不点击广告、分享、排行等其他区域。
该动作由用户授权用于连续冲分，同一时刻必须可见游戏窗口且在前台。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import capture
import quick_vision as vision


def find_restart_icon(frame_bgr: np.ndarray):
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    mask = ((h > 35) & (h < 95) & (s > 70) & (v > 100)).astype(np.uint8)
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
    H, W = frame_bgr.shape[:2]
    cands = []
    for i in range(1, n):
        x, y, w, hh, area = (int(q) for q in stats[i])
        if not (180 <= area <= 1200 and 18 <= w <= 48 and 18 <= hh <= 48):
            continue
        cx, cy = float(cents[i][0]), float(cents[i][1])
        if not (0.30 * W <= cx <= 0.75 * W and 0.68 * H <= cy <= 0.88 * H):
            continue
        aspect = w / max(hh, 1)
        if not (0.6 <= aspect <= 1.8):
            continue
        # 周围应有白色胶囊按钮底色
        x0, x1 = max(0, x - 25), min(W, x + w + 25)
        y0, y1 = max(0, y - 25), min(H, y + hh + 25)
        patch = frame_bgr[y0:y1, x0:x1]
        white_frac = float((patch.min(axis=2) > 225).mean())
        if white_frac < 0.25:
            continue
        cands.append((area, cx, cy, white_frac))
    if not cands:
        return None
    cands.sort(reverse=True)
    return cands[0]


def main() -> int:
    win = capture.find_game_window()
    if win is None:
        print("未找到跳一跳窗口")
        return 2
    if not capture.activate_window(win.hwnd):
        print("无法激活窗口")
        return 3
    time.sleep(0.2)
    win = capture.describe_window(win.hwnd)
    frame = capture.capture_window(win)
    res = vision.analyze_frame(frame)
    print("phase", res.phase.value, res.reasons)
    if res.phase not in (vision.GamePhase.MENU, vision.GamePhase.GAME_OVER, vision.GamePhase.POPUP):
        print("当前不是结算/菜单页，不点击重玩")
        return 4
    # 图标检测在标准参考坐标系中完成，再按实际窗口尺寸换算为真实点击坐标。
    icon = find_restart_icon(vision.normalize_frame(frame))
    if icon is None:
        print("未找到安全的绿色重玩图标")
        return 5
    area, cx_ref, cy_ref, white_frac = icon
    actual_w, actual_h = win.client_size
    cx = cx_ref * actual_w / vision.REFERENCE_SIZE[0]
    cy = cy_ref * actual_h / vision.REFERENCE_SIZE[1]
    abs_x = int(round(win.client_origin[0] + cx))
    abs_y = int(round(win.client_origin[1] + cy))
    print(f"restart icon ref=({cx_ref:.1f},{cy_ref:.1f}) actual_rel=({cx:.1f},{cy:.1f}) abs=({abs_x},{abs_y}) area={area} white_frac={white_frac:.2f}")
    import pyautogui
    pyautogui.PAUSE = 0.0
    pyautogui.click(x=abs_x, y=abs_y)
    time.sleep(0.8)
    win2 = capture.describe_window(win.hwnd)
    frame2 = capture.capture_window(win2)
    res2 = vision.analyze_frame(frame2)
    print("after click phase", res2.phase.value, "score", __import__("score_ocr").read_score(frame2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
