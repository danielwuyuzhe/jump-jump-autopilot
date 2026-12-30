"""S0 总控：Windows 客户端窗口定位与截图工具。

只读取窗口几何并截取屏幕可见像素，不修改微信窗口内容，不发送任何输入事件。
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import mss
import numpy as np
from PIL import Image

try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

_user32 = ctypes.WinDLL("user32", use_last_error=True)
_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
_EnumWindowsProc = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)

# 64 位安全的 Win32 签名，避免默认 c_int 截断 HWND / 线程 ID。
_user32.GetForegroundWindow.argtypes = []
_user32.GetForegroundWindow.restype = wt.HWND
_user32.GetWindowTextLengthW.argtypes = [wt.HWND]
_user32.GetWindowTextLengthW.restype = ctypes.c_int
_user32.GetWindowTextW.argtypes = [wt.HWND, wt.LPWSTR, ctypes.c_int]
_user32.GetWindowTextW.restype = ctypes.c_int
_user32.IsWindow.argtypes = [wt.HWND]
_user32.IsWindow.restype = wt.BOOL
_user32.IsWindowVisible.argtypes = [wt.HWND]
_user32.IsWindowVisible.restype = wt.BOOL
_user32.IsIconic.argtypes = [wt.HWND]
_user32.IsIconic.restype = wt.BOOL
_user32.GetWindowRect.argtypes = [wt.HWND, ctypes.POINTER(wt.RECT)]
_user32.GetWindowRect.restype = wt.BOOL
_user32.GetClientRect.argtypes = [wt.HWND, ctypes.POINTER(wt.RECT)]
_user32.GetClientRect.restype = wt.BOOL
_user32.ClientToScreen.argtypes = [wt.HWND, ctypes.POINTER(wt.POINT)]
_user32.ClientToScreen.restype = wt.BOOL
_user32.EnumWindows.argtypes = [_EnumWindowsProc, wt.LPARAM]
_user32.EnumWindows.restype = wt.BOOL
_user32.ShowWindow.argtypes = [wt.HWND, ctypes.c_int]
_user32.ShowWindow.restype = wt.BOOL
_user32.BringWindowToTop.argtypes = [wt.HWND]
_user32.BringWindowToTop.restype = wt.BOOL
_user32.SetForegroundWindow.argtypes = [wt.HWND]
_user32.SetForegroundWindow.restype = wt.BOOL
_user32.SetFocus.argtypes = [wt.HWND]
_user32.SetFocus.restype = wt.HWND
_user32.GetWindowThreadProcessId.argtypes = [wt.HWND, ctypes.POINTER(wt.DWORD)]
_user32.GetWindowThreadProcessId.restype = wt.DWORD
_user32.AttachThreadInput.argtypes = [wt.DWORD, wt.DWORD, wt.BOOL]
_user32.AttachThreadInput.restype = wt.BOOL
_kernel32.GetCurrentThreadId.argtypes = []
_kernel32.GetCurrentThreadId.restype = wt.DWORD


@dataclass(frozen=True)
class WindowRect:
    left: int
    top: int
    width: int
    height: int

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height


@dataclass
class GameWindow:
    hwnd: int
    title: str
    window_rect: WindowRect
    client_origin: tuple[int, int]
    client_size: tuple[int, int]
    is_foreground: bool
    is_minimized: bool


def _window_text(hwnd: int) -> str:
    n = int(_user32.GetWindowTextLengthW(hwnd))
    if n < 0:
        return ""
    buf = ctypes.create_unicode_buffer(n + 1)
    _user32.GetWindowTextW(hwnd, buf, n + 1)
    return buf.value


def describe_window(hwnd: int) -> Optional[GameWindow]:
    """按精确句柄读取窗口状态；无效、不可见或几何读取失败返回 None。"""
    hwnd = int(hwnd)
    if not _user32.IsWindow(hwnd) or not _user32.IsWindowVisible(hwnd):
        return None
    title = _window_text(hwnd)
    if not title.strip():
        return None
    wr = wt.RECT()
    if not _user32.GetWindowRect(hwnd, ctypes.byref(wr)):
        return None
    pt = wt.POINT(0, 0)
    cr = wt.RECT()
    if not _user32.ClientToScreen(hwnd, ctypes.byref(pt)):
        return None
    if not _user32.GetClientRect(hwnd, ctypes.byref(cr)):
        return None
    return GameWindow(
        hwnd=hwnd,
        title=title,
        window_rect=WindowRect(int(wr.left), int(wr.top), int(wr.right - wr.left), int(wr.bottom - wr.top)),
        client_origin=(int(pt.x), int(pt.y)),
        client_size=(int(cr.right - cr.left), int(cr.bottom - cr.top)),
        is_foreground=(int(_user32.GetForegroundWindow() or 0) == hwnd),
        is_minimized=bool(_user32.IsIconic(hwnd)),
    )


def list_windows() -> list[GameWindow]:
    found: list[GameWindow] = []

    def _cb(hwnd, _lparam):
        info = describe_window(hwnd)
        if info is not None:
            found.append(info)
        return True

    _user32.EnumWindows(_EnumWindowsProc(_cb), 0)
    return found


def find_game_window(keyword: str = "跳一跳", min_size: tuple[int, int] = (200, 200)) -> Optional[GameWindow]:
    """按标题关键字找游戏窗口。避开最小化或过小的悬浮缩略图。"""
    candidates = []
    for info in list_windows():
        if keyword not in info.title:
            continue
        # 桌面版窗口标题为“跳一跳自动助手”，包含游戏名关键字；不能把它自己当成游戏窗口。
        if "自动助手" in info.title or "Autopilot" in info.title:
            continue
        if info.is_minimized:
            continue
        w, h = info.client_size
        if w < min_size[0] or h < min_size[1]:
            continue
        candidates.append(info)
    if not candidates:
        return None
    candidates.sort(key=lambda x: (x.is_foreground, x.client_size[0] * x.client_size[1]), reverse=True)
    return candidates[0]


def activate_window(hwnd: int) -> bool:
    """把指定窗口带到前台并确认。只做窗口激活，不点击、不输入文字。"""
    hwnd = int(hwnd)
    if not _user32.IsWindow(hwnd):
        return False
    _user32.ShowWindow(hwnd, 9)  # SW_RESTORE
    fg = int(_user32.GetForegroundWindow() or 0)
    cur_tid = int(_kernel32.GetCurrentThreadId())
    fg_tid = int(_user32.GetWindowThreadProcessId(fg, None)) if fg else 0
    attached = False
    if fg_tid and fg_tid != cur_tid:
        attached = bool(_user32.AttachThreadInput(cur_tid, fg_tid, True))
    try:
        _user32.BringWindowToTop(hwnd)
        _user32.SetForegroundWindow(hwnd)
        _user32.SetFocus(hwnd)
    finally:
        if attached:
            _user32.AttachThreadInput(cur_tid, fg_tid, False)
    for _ in range(10):
        if int(_user32.GetForegroundWindow() or 0) == hwnd:
            return True
        time.sleep(0.05)
    return False


def grab_region(left: int, top: int, width: int, height: int) -> np.ndarray:
    """抓取屏幕绝对坐标区域（支持副屏负坐标），返回 BGR 顺序的 uint8 数组。"""
    if width <= 0 or height <= 0:
        raise ValueError("invalid capture region")
    with mss.mss() as sct:
        shot = sct.grab({"left": int(left), "top": int(top), "width": int(width), "height": int(height)})
    bgra = np.frombuffer(shot.bgra, dtype=np.uint8).reshape(shot.height, shot.width, 4)
    return bgra[:, :, :3].copy()


def capture_window(info: GameWindow) -> np.ndarray:
    """截取窗口客户区，返回 BGR 数组。"""
    w, h = info.client_size
    return grab_region(info.client_origin[0], info.client_origin[1], w, h)


def save_bgr(path: str | Path, image_bgr: np.ndarray) -> None:
    """支持中文路径的 PNG 保存。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rgb = np.ascontiguousarray(image_bgr[:, :, ::-1])
    Image.fromarray(rgb).save(path)


if __name__ == "__main__":
    win = find_game_window()
    if win is None:
        print("未找到跳一跳窗口")
        raise SystemExit(1)
    frame = capture_window(win)
    out = Path(__file__).resolve().parents[2] / "90_数据与产物" / "screenshots" / "real" / f"preview_{int(time.time())}.png"
    save_bgr(out, frame)
    print(f"hwnd={win.hwnd} title={win.title!r} client_origin={win.client_origin} size={win.client_size} fg={win.is_foreground} -> {out}")
