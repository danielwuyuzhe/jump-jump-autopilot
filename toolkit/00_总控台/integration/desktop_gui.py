"""跳一跳自动助手 · Windows 桌面图形入口。

面向普通用户：双击一个 exe 即可使用；依赖、OCR 模板与参考模型随程序打包，
无需手动创建 venv、执行 pip 或分辨 Markdown/脚本文件。
"""
from __future__ import annotations

import os
import re
import shutil
import sys
import threading
import time
import traceback
from pathlib import Path

if "--smoke-test" in sys.argv:
    # 仅用于打包后自检
    pass

import tkinter as tk
from tkinter import ttk, scrolledtext

NAVY = "#1e304c"
TEAL = "#147e8a"
ORANGE = "#e98a25"
BG = "#f3f7fb"
CARD = "#ffffff"
GRAY = "#647180"
RED = "#c43c3c"


def _prepare_home() -> Path:
    if getattr(sys, "frozen", False):
        res_root = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
        boot = res_root / "bootstrap"
    else:
        project = Path(__file__).resolve().parents[2]
        boot = project
    home = Path(os.environ.get("JUMP_DESKTOP_HOME") or (Path(os.environ.get("LOCALAPPDATA") or str(Path.home())) / "JumpJumpAutopilot"))
    home.mkdir(parents=True, exist_ok=True)
    for rel in ("90_数据与产物/digit_ocr/templates.npz", "90_数据与产物/calibration/model_state.json"):
        src = boot / rel
        dst = home / rel
        if src.exists() and not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    os.environ["JUMP_APP_HOME"] = str(home)
    return home


HOME = _prepare_home()
if getattr(sys, "frozen", False):
    _code_root = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
else:
    _code_root = Path(__file__).resolve().parents[2]
for _extra in (_code_root, _code_root / "00_总控台" / "contracts", _code_root / "00_总控台" / "integration",
               _code_root / "02_决策控制", _code_root / "03_安全护栏", Path(__file__).resolve().parent):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))
import capture  # type: ignore  # noqa: E402
import quick_vision as vision  # type: ignore  # noqa: E402
import score_ocr  # type: ignore  # noqa: E402
import run_live  # type: ignore  # noqa: E402
import restart_game  # type: ignore  # noqa: E402


class DesktopApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("跳一跳自动助手")
        self.geometry("900x760")
        self.minsize(820, 680)
        self.configure(bg=BG)
        self.option_add("*Font", ("Microsoft YaHei UI", 10))
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("Card.TFrame", background=CARD, relief="flat")
        style.configure("Title.TLabel", background=NAVY, foreground="white", font=("Microsoft YaHei UI", 21, "bold"))
        style.configure("Sub.TLabel", background=NAVY, foreground="#d7e6ee", font=("Microsoft YaHei UI", 10))
        style.configure("Body.TLabel", background=CARD, foreground=NAVY, font=("Microsoft YaHei UI", 11))
        style.configure("Muted.TLabel", background=CARD, foreground=GRAY, font=("Microsoft YaHei UI", 9))
        style.configure("Status.TLabel", background=CARD, foreground=TEAL, font=("Microsoft YaHei UI", 16, "bold"), wraplength=790, justify="left")
        style.configure("Hint.TLabel", background=CARD, foreground=NAVY, font=("Microsoft YaHei UI", 10), wraplength=790, justify="left")
        style.configure("Primary.TButton", font=("Microsoft YaHei UI", 13, "bold"), padding=(18, 12), foreground="white", background=TEAL)
        style.map("Primary.TButton", background=[("active", "#0f6872"), ("disabled", "#9bb5b9")], foreground=[("disabled", "#eef4f5")])
        style.configure("Live.TButton", font=("Microsoft YaHei UI", 13, "bold"), padding=(18, 12), foreground="white", background=ORANGE)
        style.map("Live.TButton", background=[("active", "#c97518"), ("disabled", "#d7c3ab")], foreground=[("disabled", "#f7f1e8")])
        style.configure("Stop.TButton", font=("Microsoft YaHei UI", 12, "bold"), padding=(14, 10), foreground="white", background=RED)
        style.map("Stop.TButton", background=[("active", "#9e2f2f"), ("disabled", "#d8b4b4")])
        style.configure("Ghost.TButton", font=("Microsoft YaHei UI", 11), padding=(12, 9))
        self.q: "queue.Queue[tuple]" = __import__("queue").Queue()
        self.busy = False
        self.last_score = None
        self._buf = ""
        self._build_ui()
        self.after(80, self._poll)
        if "--smoke-test" in sys.argv:
            self.after(900, self._smoke_finish)

    def _smoke_finish(self) -> None:
        (HOME / "smoke_ok.txt").write_text("ok", encoding="utf-8")
        self.destroy()

    def _build_ui(self) -> None:
        header = tk.Frame(self, bg=NAVY, height=104)
        header.pack(fill="x")
        header.pack_propagate(False)
        tk.Label(header, text="跳一跳自动助手", bg=NAVY, fg="white", font=("Microsoft YaHei UI", 22, "bold")).pack(anchor="w", padx=28, pady=(17, 0))
        tk.Label(header, text="电脑版微信《跳一跳》· 本地识别与在线学习 · 打开即用，无需安装 Python 或配置环境", bg=NAVY, fg="#d7e6ee", font=("Microsoft YaHei UI", 10)).pack(anchor="w", padx=30, pady=(4, 0))

        wrap = tk.Frame(self, bg=BG)
        wrap.pack(fill="both", expand=True, padx=20, pady=14)

        card = ttk.Frame(wrap, style="Card.TFrame", padding=18)
        card.pack(fill="x")
        self.status_var = tk.StringVar(value="准备就绪：请先在电脑版微信中打开“跳一跳”，停在可跳画面。")
        ttk.Label(card, textvariable=self.status_var, style="Status.TLabel").pack(anchor="w", fill="x")
        hint = ("使用顺序：① 在电脑版微信里打开游戏并停在可跳画面 → ② 点击“检查游戏窗口” → ③ 点击“试看识别”（只识别、不点击）→ ④ 点击“开始自动跳”。\n"
                "运行中请保持游戏窗口在前台，不要移动鼠标或操作键盘；需要终止时按 Esc，或切换回来点“紧急停止”。")
        ttk.Label(card, text=hint, style="Hint.TLabel").pack(anchor="w", fill="x", pady=(10, 6))

        row = ttk.Frame(card, style="Card.TFrame")
        row.pack(fill="x", pady=(10, 4))
        self.check_btn = ttk.Button(row, text="① 检查游戏窗口", style="Primary.TButton", command=lambda: self._start("check"))
        self.check_btn.pack(side="left", padx=(0, 8))
        self.dry_btn = ttk.Button(row, text="② 试看识别（不点击）", style="Primary.TButton", command=lambda: self._start("dry"))
        self.dry_btn.pack(side="left", padx=(0, 8))
        self.stop_btn = ttk.Button(row, text="紧急停止", style="Stop.TButton", command=self._stop, state="disabled")
        self.stop_btn.pack(side="right")
        self.restart_btn = ttk.Button(row, text="重新来一局", style="Ghost.TButton", command=lambda: self._start("restart"))
        self.restart_btn.pack(side="right", padx=(0, 8))

        row2 = ttk.Frame(card, style="Card.TFrame")
        row2.pack(fill="x", pady=(8, 2))
        ttk.Label(row2, text="本次自动跳：", style="Body.TLabel").pack(side="left")
        self.jumps_var = tk.StringVar(value="10 跳（建议第一次选 5~10 跳）")
        self.jumps_box = ttk.Combobox(row2, textvariable=self.jumps_var, state="readonly", width=34,
                                      values=("5 跳（先小试）", "10 跳（建议第一次选 5~10 跳）", "20 跳", "30 跳", "50 跳"))
        self.jumps_box.pack(side="left", padx=(0, 12))
        self.live_btn = ttk.Button(row2, text="③ 开始自动跳", style="Live.TButton", command=lambda: self._start("live"))
        self.live_btn.pack(side="left")
        ttk.Label(card, text="默认规则：不设分数上限；连续 15 次命中中心后，第 16 跳自动落到普通 +1 点。异常会自动停下。", style="Muted.TLabel").pack(anchor="w", pady=(10, 0))

        log_card = ttk.Frame(wrap, style="Card.TFrame", padding=(14, 10))
        log_card.pack(fill="both", expand=True, pady=(12, 0))
        top = tk.Frame(log_card, bg=CARD)
        top.pack(fill="x")
        tk.Label(top, text="运行详情（遇到问题时可截图或复制给 AI）", bg=CARD, fg=GRAY, font=("Microsoft YaHei UI", 9)).pack(side="left")
        tk.Button(top, text="清空", command=self._clear_log, bg="#e9eff4", fg=NAVY, relief="flat", padx=10, pady=2).pack(side="right")
        self.log = scrolledtext.ScrolledText(log_card, height=16, bg="#0f1a2a", fg="#d8e7f0", insertbackground="white", relief="flat", font=("Consolas", 9), wrap="word")
        self.log.pack(fill="both", expand=True, pady=(6, 0))
        self._append_line("跳一跳自动助手已启动。所有图像与日志只保存在本机：" + str(HOME))
        self._append_line("请先在电脑版微信打开《跳一跳》，然后按 ① → ② → ③ 的顺序操作。")

    def _append_line(self, text: str) -> None:
        self.log.insert("end", text + "\n")
        self.log.see("end")

    def _clear_log(self) -> None:
        self.log.delete("1.0", "end")

    def _set_busy(self, busy: bool) -> None:
        self.busy = busy
        state = "disabled" if busy else "normal"
        for b in (self.check_btn, self.dry_btn, self.live_btn, self.restart_btn, self.jumps_box):
            b.configure(state="disabled" if busy else ("readonly" if b is self.jumps_box else "normal"))
        self.stop_btn.configure(state="normal" if busy else "disabled")
        if busy:
            self.check_btn.configure(state="disabled")
            # 继续保留统一样式
            for b in (self.check_btn, self.dry_btn, self.live_btn, self.restart_btn):
                b.configure(state="disabled")

    def _stop(self) -> None:
        run_live._STOP_EVENT.set()
        self.status_var.set("正在紧急停止并释放鼠标，请稍候……")
        self._append_line("[用户] 点击了紧急停止。")

    def _start(self, kind: str) -> None:
        if self.busy:
            return
        self._set_busy(True)
        self.status_var.set({"check": "正在只读检查游戏窗口与识别结果……", "dry": "正在试看识别：只读取画面，不会点击鼠标……", "live": "正在开始自动跳，请保持游戏窗口在前台，不要动鼠标……", "restart": "正在尝试点击游戏内的“再玩一局”……"}[kind])
        run_live._STOP_EVENT.clear()
        self._append_line("")
        self._append_line("──────── " + {"check": "检查游戏窗口", "dry": "试看识别（不点击）", "live": "开始自动跳", "restart": "重新来一局"}[kind] + " ────────")
        threading.Thread(target=self._worker, args=(kind,), daemon=True).start()

    def _bring_forward(self) -> None:
        try:
            self.lift()
            self.focus_force()
        except Exception:
            pass

    def _worker(self, kind: str) -> None:
        old_stdout = sys.stdout
        stream = _QueueStream(self.q)
        sys.stdout = stream
        rc = 1
        try:
            if kind == "check":
                rc = self._check_window()
            elif kind == "dry":
                win = capture.find_game_window()
                if win is not None:
                    capture.activate_window(win.hwnd)
                    time.sleep(0.25)
                sys.argv = ["run_live.py", "--max-jumps", "1"]
                rc = run_live.main()
            elif kind == "live":
                n = int(self.jumps_var.get().split(" ")[0])
                sys.argv = ["run_live.py", "--live", "--max-jumps", str(n)]
                rc = run_live.main()
            elif kind == "restart":
                sys.argv = ["restart_game.py"]
                rc = restart_game.main()
        except BaseException as exc:
            self.q.put(("log", "内部异常：" + repr(exc) + "\n" + traceback.format_exc()))
            rc = 99
        finally:
            sys.stdout = old_stdout
            self.q.put(("done", kind, rc))

    def _check_window(self) -> int:
        win = capture.find_game_window()
        if win is None:
            self.q.put(("status", "没有找到游戏窗口：请先在电脑版微信打开“跳一跳”。"))
            return 3
        capture.activate_window(win.hwnd)
        time.sleep(0.25)
        d = capture.describe_window(win.hwnd)
        if d is None or d.is_minimized:
            self.q.put(("status", "游戏窗口当前不可用或已最小化，请恢复窗口后重试。"))
            return 3
        frame = capture.capture_window(d)
        res = vision.analyze_frame(frame)
        score = score_ocr.read_score(frame)
        # 不同笔记本/DPI 下窗口客户区可能整体缩放；只要保持竖屏近似比例且大小合理，
        # 视觉与 OCR 会统一映射到 662×1245 标准坐标系，鼠标坐标再映射回真实窗口。
        cw, ch = d.client_size
        ratio = cw / max(ch, 1)
        ref_ratio = 662.0 / 1245.0
        size_ok = (280 <= cw <= 1200 and 500 <= ch <= 2000 and abs(ratio / ref_ratio - 1.0) <= 0.08)
        self.q.put(("log", f"窗口客户区={d.client_size} 标准尺寸={(662,1245)} OCR={score} phase={res.phase.value} piece={res.piece} target={res.target}"))
        if not size_ok:
            self.q.put(("status", f"发现游戏窗口，但当前窗口尺寸为 {d.client_size}，比例不符合竖屏游戏窗口要求。请调整窗口后再试，暂时不要自动跳。"))
            return 4
        if res.phase is vision.GamePhase.READY and res.piece is not None and res.target is not None:
            sc = f"，当前得分约 {score} 分" if score is not None else ""
            self.q.put(("status", f"检查通过：已找到棋子和下一个目标{sc}。接下来可以点击“试看识别（不点击）”。"))
            return 0
        if res.phase in (vision.GamePhase.MENU, vision.GamePhase.GAME_OVER, vision.GamePhase.POPUP):
            self.q.put(("status", "当前不是可跳画面（可能在结算或菜单）。请点“重新来一局”，或手动回到游戏画面后再检查。"))
        else:
            self.q.put(("status", "已找到游戏窗口，但暂时没识别到棋子和目标。请让游戏画面完整显示（不要被其他窗口挡住）后再检查。"))
        return 5

    def _poll(self) -> None:
        try:
            while True:
                item = self.q.get_nowait()
                tag = item[0]
                if tag == "log":
                    self._handle_log(item[1])
                elif tag == "status":
                    self.status_var.set(item[1])
                elif tag == "done":
                    self._on_done(item[1], item[2])
        except Exception:
            pass
        self.after(80, self._poll)

    def _handle_log(self, chunk: str) -> None:
        self.log.insert("end", chunk)
        self.log.see("end")
        self._buf += chunk
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            m = re.search(r"JUMP (\d+) score=(\d+)", line)
            if m:
                self.last_score = int(m.group(2))
                self.status_var.set(f"正在进行第 {m.group(1)} 跳，当前得分 {m.group(2)}…… 请勿移动鼠标")
                continue
            m = re.search(r"score (\d+)->(\d+) \(([+-]?\d+)\)", line)
            if m:
                self.last_score = int(m.group(2))
                delta = int(m.group(3))
                tip = f"得分 {m.group(1)} → {m.group(2)}"
                if delta > 0:
                    self.status_var.set(tip + f"（+{delta}）。继续自动跳……")
                else:
                    self.status_var.set(tip + "（本跳未得分，正在核对画面）……")
                continue
            if "落点未得到得分增长" in line or "当前画面不是可识别的 READY" in line or "落点后画面为" in line or "得分 OCR 异常" in line:
                self.status_var.set("本次已自动停下：画面未确认继续条件。详情见下方日志，可修复后再试。")
            elif "检测到 Esc" in line or "abort_requested" in line:
                self.status_var.set("已执行紧急停止，鼠标已释放。")

    def _on_done(self, kind: str, rc: int) -> None:
        self._set_busy(False)
        self._bring_forward()
        if kind == "check":
            if rc == 0:
                pass  # 状态已由检查函数设置
            elif rc in (3, 4, 5):
                pass
        elif rc == 0:
            if kind == "live":
                sc = f"，当前分数约 {self.last_score} 分" if self.last_score is not None else ""
                self.status_var.set(f"本次自动跳已完成{sc}。可以继续点击“开始自动跳”，或关闭程序休息。")
            elif kind == "dry":
                self.status_var.set("试看识别完成：以上只读取了画面，没有点击。确认正常后可点击“开始自动跳”。")
            elif kind == "restart":
                self.status_var.set("已尝试重新开始。请点击“检查游戏窗口”确认已进入可跳画面。")
        else:
            if run_live._STOP_EVENT.is_set() or rc == 9:
                self.status_var.set("已紧急停止，鼠标已释放。当前游戏进度会保留。")
            elif kind == "restart":
                self.status_var.set("未找到可安全点击的“再玩一局”按钮。请手动点击游戏的“再玩一局”，再点检查。")
            else:
                self.status_var.set("本次已安全停止（未完成全部跳数）。可以查看下方最后几行，或截图发给 AI 帮你判断原因。")
        self._append_line(f"[结束] 返回码 {rc}")


class _QueueStream:
    def __init__(self, q) -> None:
        self.q = q

    def write(self, s: str) -> int:
        if s:
            self.q.put(("log", s))
        return len(s)

    def flush(self) -> None:
        pass


if __name__ == "__main__":
    app = DesktopApp()
    app.mainloop()

