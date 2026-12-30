"""S0 总控集成：PC 端跳一跳全自动循环入口（P2 干跑 / P3-P5 实跳）。

默认干跑，只有显式 --live 才武装真实鼠标；每次真实按压前必须通过 SafetyGovernor.approve，
并在执行器 mouseDown 前再次核对同一窗口句柄、前台状态、窗口几何与按压坐标。
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import sys
import threading
import time
import uuid
from pathlib import Path

import cv2
import numpy as np

# 桌面版可通过 JUMP_APP_HOME 指定可写的用户数据目录；源码/工具包运行保持原布局。
ROOT = Path(os.environ.get("JUMP_APP_HOME") or Path(__file__).resolve().parents[2]).resolve()
for extra in (ROOT / "00_总控台" / "contracts", ROOT / "00_总控台" / "integration",
              ROOT / "02_决策控制", ROOT / "03_安全护栏"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import capture  # type: ignore  # noqa: E402
import quick_vision as vision  # type: ignore  # noqa: E402
import control  # type: ignore  # noqa: E402
import safety  # type: ignore  # noqa: E402
import score_ocr  # type: ignore  # noqa: E402
import failure_lab  # type: ignore  # noqa: E402
from jump_contracts import (  # noqa: E402
    ActionResult, GamePhase, JumpPlan, LandingObservation, PerceptionResult,
    Point, Rect, RunMode, WindowInfo,
)

RUNS = ROOT / "90_数据与产物" / "screenshots" / "runs"
ANNOTATED = ROOT / "90_数据与产物" / "annotated"
LOGS = ROOT / "90_数据与产物" / "logs"
CALIB = ROOT / "90_数据与产物" / "calibration"
MODEL_STATE_PATH = CALIB / "model_state.json"
SAMPLE_LOG_PATH = CALIB / "samples.jsonl"
COMBO_STATE_PATH = CALIB / "combo_state.json"
# 最终策略：不设分数上限；默认连续 15 次中心后，第 16 跳主动落到普通 +1 点。
SHORT_TERM_GOAL = 2500
MAX_CENTER_STREAK = 15
# 主动打断连击：跳近约 22px，远大于中心判定约 6px，同时仍在方块顶面内
BREAK_OFFSET_PX = -30.0  # 无 bbox 的白点/纹理目标兜底：跳近约 30px 打断中心连击


def adaptive_break_offset_px(target, direction) -> float:
    """根据目标顶面几何选择安全的非中心落点偏移（负值=跳近）。

    菱形/方形顶面按菱形边界估算，取约 32%；圆盘/圆柱按椭圆边界估算，取约 75%。
    既明显偏离中心，又给边界留出安全余量。
    """
    mag = abs(BREAK_OFFSET_PX)
    if target is not None and getattr(target, "bbox", None) is not None:
        w = float(target.bbox.width)
        h = float(target.bbox.height)
        dx, dy = float(direction[0]), float(direction[1])
        if w > 4 and h > 4:
            if target.kind == "round_top_face":
                denom = math.hypot(dx / (w / 2.0), dy / (h / 2.0))
                boundary = (1.0 / denom) if denom > 1e-9 else 0.0
                # 圆形顶面最多取边界 78%，同时必须离边缘至少 16px（小药瓶等小圆顶安全优先）
                mag = min(0.78 * boundary, max(10.0, boundary - 16.0))
            else:
                l1 = abs(dx) / (w / 2.0) + abs(dy) / (h / 2.0)
                boundary = (1.0 / l1) if l1 > 1e-9 else 0.0
                mag = min(0.62 * boundary, max(10.0, boundary - 12.0))
            mag = max(10.0, min(46.0, mag))
    return -float(mag)
for _d in (RUNS, ANNOTATED, LOGS, CALIB):
    _d.mkdir(parents=True, exist_ok=True)


def load_model_state(model: control.UBACModel) -> bool:
    if not MODEL_STATE_PATH.exists():
        return False
    try:
        data = json.loads(MODEL_STATE_PATH.read_text(encoding="utf-8"))
        mean = np.asarray(data["posterior_mean"], dtype=float)
        cov = np.asarray(data["posterior_covariance"], dtype=float)
        if mean.shape != (2,) or cov.shape != (2, 2):
            return False
        model._mean = mean.copy()
        model._cov = cov.copy()
        model._sample_count = int(data.get("sample_count", 0))
        return True
    except Exception as exc:
        print(f"读取模型状态失败，使用先验: {exc}", flush=True)
        return False


def save_model_state(model: control.UBACModel) -> None:
    data = {
        "posterior_mean": model.posterior_mean.tolist(),
        "posterior_covariance": model.posterior_covariance.tolist(),
        "sample_count": int(model.sample_count),
        "updated_at": time.time(),
        "note": "U-BAC posterior for press_ms = w0 + w1 * actual_displacement_px",
    }
    tmp = MODEL_STATE_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(MODEL_STATE_PATH)


def reconcile_combo_state(saved_score: int, saved_streak: int, current_score: int) -> int:
    """跨会话核对得分与连击数。

    特殊方块奖励动画可能在上一批结束后才把分数补上（实测 453→483），
    此时分数比存档多出奖励分，但连击数不应清零；若上一跳的落点帧在动画中途
    被读到，也可能少记一次中心命中。按下一跳的常见得分增量反推一次；无法确认
    的正增量一律保守按已满连击处理（下一跳主动打断），绝不无依据地连续命中中心。
    """
    if current_score == saved_score:
        return max(0, saved_streak)
    delta = int(current_score) - int(saved_score)
    if current_score <= 0 or delta < 0:
        return 0
    k = max(0, int(saved_streak))
    bonus = (5, 10, 15, 20, 25, 30, 35, 40)
    next_center = min(2 * (k + 1), 32)
    if delta == next_center or any(delta == next_center + b for b in bonus):
        return k + 1
    if delta == 1 or any(delta == 1 + b for b in bonus):
        return 0
    if delta in bonus:
        return k
    # 未知的正增量无法排除已经多跳了中心，保守当作连击已满，下一跳直接主动打断。
    return MAX_CENTER_STREAK


def load_combo_state(current_score: int) -> int:
    """读取当前局连击计数；与当前画面得分一致或能由得分动画解释时沿用，否则保守处理。"""
    if current_score <= 0 or not COMBO_STATE_PATH.exists():
        return 0
    try:
        data = json.loads(COMBO_STATE_PATH.read_text(encoding="utf-8"))
        return reconcile_combo_state(int(data.get("score", -1)), int(data.get("center_streak", 0)), int(current_score))
    except Exception as exc:
        print(f"读取连击状态失败，按 0 处理: {exc}", flush=True)
    return 0


def save_combo_state(score: int, center_streak: int, run_id: str) -> None:
    data = {"score": int(score), "center_streak": int(center_streak),
            "updated_at": time.time(), "run_id": run_id}
    tmp = COMBO_STATE_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(COMBO_STATE_PATH)


_STOP_EVENT = threading.Event()


def esc_pressed() -> bool:
    """读取 Esc 物理键，或桌面界面点击“紧急停止”后设置的停止事件。"""
    state = ctypes.windll.user32.GetAsyncKeyState(0x1B)
    return bool(int(state) & 0x8000) or _STOP_EVENT.is_set()


def virtual_screen_bounds():
    u = capture._user32
    left = int(u.GetSystemMetrics(76))
    top = int(u.GetSystemMetrics(77))
    width = int(u.GetSystemMetrics(78))
    height = int(u.GetSystemMetrics(79))
    return safety.ScreenBounds(left, top, width, height)


def attach_window(result: PerceptionResult, win: capture.GameWindow) -> PerceptionResult:
    result.window = WindowInfo(
        rect=Rect(win.client_origin[0], win.client_origin[1], win.client_size[0], win.client_size[1]),
        title=win.title, confidence=1.0, handle=win.hwnd,
    )
    return result


def save_rgb_png(path: Path, bgr: np.ndarray) -> None:
    capture.save_bgr(path, bgr)


def wait_until_stable(expected_hwnd: int, *, min_wait_s: float, timeout_s: float,
                      interval_s: float = 0.07, diff_threshold: float = 1.2,
                      stable_needed: int = 3, abort_check=None, baseline_frame=None,
                      motion_threshold: float = 0.8) -> dict:
    """等待原窗口画面稳定。只认原句柄，失焦/窗口消失/超时都返回 ok=False；不切换其他窗口。

    若提供起跳前 baseline_frame，必须先观察到相对 baseline 的明显画面变化（确认已起跳/移动），
    然后才允许把后续静止帧判为落地稳定，避免松手瞬间短暂静止被误判为已完成。
    """
    t0 = time.monotonic()
    time.sleep(min_wait_s)
    last = None
    stable = 0
    saw_motion = baseline_frame is None
    diffs: list[float] = []
    current = None
    frame = None
    while time.monotonic() - t0 < timeout_s:
        if abort_check is not None and abort_check():
            return {"ok": False, "reason": "abort_requested", "frame": frame, "win": current,
                    "diffs": diffs, "elapsed": time.monotonic() - t0}
        cur = capture.describe_window(expected_hwnd)
        if cur is None or cur.is_minimized:
            return {"ok": False, "reason": "window_unavailable", "frame": frame, "win": current,
                    "diffs": diffs, "elapsed": time.monotonic() - t0}
        if not cur.is_foreground:
            return {"ok": False, "reason": "lost_focus", "frame": frame, "win": cur,
                    "diffs": diffs, "elapsed": time.monotonic() - t0}
        current = cur
        frame = capture.capture_window(current)
        if not saw_motion and baseline_frame is not None and baseline_frame.shape == frame.shape:
            mb = float(np.mean(np.abs(frame.astype(np.int16) - baseline_frame.astype(np.int16))))
            if mb > motion_threshold:
                saw_motion = True
        if last is not None and last.shape == frame.shape:
            d = float(np.mean(np.abs(frame.astype(np.int16) - last.astype(np.int16))))
            diffs.append(round(d, 3))
            if d <= diff_threshold:
                stable += 1
            else:
                stable = 0
            if stable >= stable_needed and saw_motion:
                return {"ok": True, "reason": "stable", "frame": frame, "win": current,
                        "diffs": diffs, "elapsed": time.monotonic() - t0}
        last = frame
        time.sleep(interval_s)
    return {"ok": False, "reason": "timeout", "frame": frame, "win": current,
            "diffs": diffs, "elapsed": time.monotonic() - t0}


def print_perception(tag: str, res: PerceptionResult) -> None:
    piece = None if res.piece is None else f"({res.piece.base.x:.1f},{res.piece.base.y:.1f}) conf={res.piece.confidence:.2f}"
    target = None if res.target is None else f"({res.target.center.x:.1f},{res.target.center.y:.1f}) conf={res.target.confidence:.2f} {res.target.kind}"
    print(f"[{tag}] phase={res.phase.value} phase_conf={res.phase_confidence:.2f} piece={piece} target={target} reasons={res.reasons}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="显式武装真实鼠标；不加则只干跑")
    ap.add_argument("--max-jumps", type=int, default=1)
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--profile", default="练习")
    ap.add_argument("--post-wait", type=float, default=0.45, help="松开后开始等待稳定的最短秒数")
    ap.add_argument("--settle-timeout", type=float, default=4.0)
    ap.add_argument("--no-explore", action="store_true")
    args = ap.parse_args()

    run_id = time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
    run_dir = RUNS / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    audit_path = LOGS / f"session_{run_id}.jsonl"
    initial = capture.find_game_window()
    if initial is None:
        print("未找到可见的跳一跳窗口", flush=True)
        return 2
    hwnd = initial.hwnd
    if args.live:
        if esc_pressed():
            print("检测到 Esc 已按下，拒绝启动实跳。", flush=True)
            return 6
        ok_fg = capture.activate_window(hwnd)
        time.sleep(0.25)
    win = capture.describe_window(hwnd)
    if win is None or win.is_minimized:
        print("窗口不可用或已最小化。", flush=True)
        return 6
    print(f"window hwnd={hwnd} title={win.title!r} client_origin={win.client_origin} size={win.client_size} foreground={win.is_foreground} live={args.live}", flush=True)
    if args.live and not win.is_foreground:
        print(f"activate_ok={ok_fg} 但窗口不在前台，拒绝实跳。", flush=True)
        return 6
    bounds = virtual_screen_bounds()
    print(f"virtual_screen bounds=({bounds.left},{bounds.top},{bounds.width},{bounds.height})", flush=True)

    audit = safety.AuditLogger(path=audit_path)
    hard_limit_ms = 1950.0   # 计划按压上限；另留 50ms 看门狗余量，绝对上限 <= 2000ms
    governor = safety.SafetyGovernor(
        config=safety.SafetyConfig(hard_max_press_ms=hard_limit_ms,
                                   max_landing_error_px=80.0,
                                   min_confidence=0.65),
        audit=audit,
    )
    mode = RunMode.ARMED if args.live else RunMode.DRY_RUN
    budget = safety.budget_for_profile(args.profile)
    budget.max_jumps = args.max_jumps
    if args.max_seconds is not None:
        budget.max_seconds = args.max_seconds
    governor.start_session(mode=mode, profile=args.profile, budget=budget)

    frame = capture.capture_window(win)
    save_rgb_png(run_dir / "jump_00_pre_raw.png", frame)
    pre_res = attach_window(vision.analyze_frame(frame), win)
    print_perception("pre00", pre_res)
    save_rgb_png(ANNOTATED / f"{run_id}_jump_00_pre_annotated.png", vision.annotate(frame, pre_res))

    if not pre_res.ready:
        print("当前画面不是可识别的 READY，未生成跳跃计划。", flush=True)
        audit.write("pre_not_ready", run_id=run_id, phase=pre_res.phase.value, reasons=pre_res.reasons)
        return 3

    W, H = win.client_size
    rel_press = (W // 2, int(H * 0.86))
    model = control.UBACModel(rng=np.random.default_rng(20261228))
    loaded_state = load_model_state(model)
    print(f"model state loaded={loaded_state} mean={model.posterior_mean.round(4).tolist()} samples={model.sample_count}", flush=True)
    if args.no_explore:
        model.set_exploration(False)

    ocr_initial = score_ocr.read_score(frame)
    current_score = 0 if ocr_initial is None else int(ocr_initial)
    center_streak = load_combo_state(current_score)
    print(f"initial_score_ocr={ocr_initial} current_score={current_score} center_streak={center_streak} score_cap=None short_term_goal={SHORT_TERM_GOAL} streak_break_after={MAX_CENTER_STREAK}", flush=True)

    if not args.live:
        distance, direction = control.plan_jump(pre_res.piece.base, pre_res.target.center)
        predicted_ms, predicted_std = model.predict_with_uncertainty(distance)
        chosen_ms, _ = model.choose_press_ms(distance)
        press_point = Point(win.client_origin[0] + rel_press[0], win.client_origin[1] + rel_press[1])
        print(f"distance={distance:.2f}px prior_predict={predicted_ms:.1f}ms std={predicted_std:.1f}ms chosen={chosen_ms:.1f}ms press_point={press_point}", flush=True)
        plan = JumpPlan(distance, direction, chosen_ms, float(1.0 / (1.0 + predicted_std / 100.0)),
                        pre_res.piece.base, pre_res.target.center)
        governor.observe(pre_res)
        decision = governor.approve(pre_res, plan, press_point, screen_bounds=bounds,
                                    window_focused=win.is_foreground)
        print(f"guard decision allowed={decision.allowed} reason={decision.reason} stop={decision.stop}", flush=True)
        audit.write("dry_run_complete", run_id=run_id)
        print("干跑结束：未发送任何鼠标事件。", flush=True)
        return 0

    jumps = []
    current_res = pre_res
    current_frame = frame
    jump_index = 0
    exit_code = 0
    last_plan_context = None
    while True:
        if esc_pressed():
            governor.emergency_stop("esc_before_jump")
            print("检测到 Esc，已急停。", flush=True)
            exit_code = 9
            break
        if governor.stop_reason is not safety.StopReason.NONE or not governor.session_active:
            print(f"会话已停止：{governor.stop_reason.value}", flush=True)
            break
        if jump_index >= args.max_jumps:
            print(f"已完成 {jump_index} 跳，达到本次 max_jumps。", flush=True)
            break
        if not current_res.ready:
            governor.observe(current_res)
            print(f"第 {jump_index + 1} 跳前感知不是 READY：{current_res.phase.value} {current_res.reasons}", flush=True)
            break
        # 审批前按同句柄重新读取实时窗口状态与几何，拒绝旧快照。
        fresh = capture.describe_window(hwnd)
        if fresh is None or fresh.is_minimized:
            governor.emergency_stop("window_unavailable_before_approve")
            exit_code = 10
            break
        if not fresh.is_foreground:
            governor.emergency_stop("window_lost_focus_before_approve")
            exit_code = 10
            break
        old_rect = Rect(fresh.client_origin[0], fresh.client_origin[1], fresh.client_size[0], fresh.client_size[1])
        captured_rect = current_res.window.rect if current_res.window is not None else None
        if captured_rect is None or (old_rect.left, old_rect.top, old_rect.width, old_rect.height) != (captured_rect.left, captured_rect.top, captured_rect.width, captured_rect.height):
            governor.emergency_stop("window_geometry_changed_before_approve")
            exit_code = 10
            break
        # 用最新窗口对象刷新当前 PerceptionResult 的 window
        attach_window(current_res, fresh)

        governor.observe(current_res)
        if governor.stop_reason is not safety.StopReason.NONE or not governor.session_active:
            print(f"observe 后停止：{governor.stop_reason.value}", flush=True)
            break

        target_distance, direction = control.plan_jump(current_res.piece.base, current_res.target.center)
        break_jump = bool(center_streak >= MAX_CENTER_STREAK)
        offset_px = 0.0
        if break_jump:
            base_offset = adaptive_break_offset_px(current_res.target, direction)
            # 保底落点至少离起跳点 20px，避免负距离
            if target_distance + base_offset < 20.0:
                base_offset = min(abs(base_offset), max(10.0, target_distance * 0.4))
            offset_px = float(base_offset)
        aim_distance = max(8.0, target_distance + offset_px)
        predicted_ms, predicted_std = model.predict_with_uncertainty(aim_distance)
        chosen_ms, _ = model.choose_press_ms(aim_distance)
        press_point = Point(fresh.client_origin[0] + rel_press[0], fresh.client_origin[1] + rel_press[1])
        plan = JumpPlan(aim_distance, direction, chosen_ms, float(1.0 / (1.0 + predicted_std / 100.0)),
                        current_res.piece.base, current_res.target.center)
        print(f"JUMP {jump_index + 1} score={current_score} streak={center_streak} break_jump={break_jump} target_dist={target_distance:.2f}px aim_dist={aim_distance:.2f}px offset={offset_px:+.1f}px predict={predicted_ms:.1f}ms std={predicted_std:.1f}ms chosen={chosen_ms:.1f}ms press_abs=({press_point.x:.0f},{press_point.y:.0f})", flush=True)
        _t = current_res.target
        last_plan_context = {
            "jump_number": jump_index + 1, "score_before": current_score, "center_streak": center_streak,
            "break_jump": break_jump, "target_distance_px": round(float(target_distance), 2),
            "aim_distance_px": round(float(aim_distance), 2), "offset_px": round(float(offset_px), 2),
            "predicted_ms": round(float(predicted_ms), 2), "chosen_ms": round(float(chosen_ms), 2),
            "piece": {"base": [round(current_res.piece.base.x, 2), round(current_res.piece.base.y, 2)],
                      "confidence": round(current_res.piece.confidence, 4), "method": current_res.piece.method},
            "target": {"center": [round(_t.center.x, 2), round(_t.center.y, 2)],
                       "confidence": round(_t.confidence, 4), "kind": _t.kind, "method": _t.method,
                       "bbox": None if _t.bbox is None else {"left": _t.bbox.left, "top": _t.bbox.top,
                                                         "width": _t.bbox.width, "height": _t.bbox.height}},
        }

        decision = governor.approve(current_res, plan, press_point, screen_bounds=bounds,
                                    window_focused=fresh.is_foreground)
        print(f"guard allowed={decision.allowed} reason={decision.reason} stop={decision.stop} stop_reason={decision.stop_reason.value}", flush=True)
        if not decision.allowed:
            if decision.stop:
                exit_code = 11
            else:
                exit_code = 4
            break

        approved_rect = Rect(fresh.client_origin[0], fresh.client_origin[1], fresh.client_size[0], fresh.client_size[1])
        approved_origin = fresh.client_origin
        approved_size = fresh.client_size

        def preflight() -> str | None:
            if esc_pressed():
                return "abort_requested"
            cur = capture.describe_window(hwnd)
            if cur is None or cur.is_minimized:
                return "window_unavailable_preflight"
            if not cur.is_foreground:
                return "window_lost_focus_preflight"
            if cur.client_origin != approved_origin or cur.client_size != approved_size:
                return "window_geometry_changed_preflight"
            if not approved_rect.contains(press_point, margin=2):
                return "press_point_out_of_bounds_preflight"
            return None

        executor = control.PyAutoGUIPressExecutor(
            bounds=approved_rect, edge_margin_px=2, min_duration_ms=1.0,
            max_duration_ms=hard_limit_ms, watchdog_grace_ms=50.0,
            fail_safe=True, preflight_check=preflight, abort_check=esc_pressed,
        )
        try:
            action: ActionResult = executor.press(plan.predicted_press_ms, press_point)
        except BaseException as exc:  # Ctrl+C / 其他非普通异常：执行器内部已释放鼠标
            governor.emergency_stop(f"executor_exception:{type(exc).__name__}:{exc}")
            print(f"执行器异常退出：{type(exc).__name__}: {exc}", flush=True)
            exit_code = 8
            break
        print(f"action executed={action.executed} duration={action.duration_ms:.1f}ms error={action.error!r}", flush=True)
        if action.executed:
            governor.record_action_result(action)
        if not action.executed or action.error:
            governor.emergency_stop("executor_error:" + (action.error or "not_executed"))
            print("执行器未正常完成，立即终止，不做落点学习或后续动作。", flush=True)
            exit_code = 7
            break
        jump_index += 1

        wait_res = wait_until_stable(
            hwnd, min_wait_s=args.post_wait, timeout_s=args.settle_timeout,
            abort_check=esc_pressed, baseline_frame=current_frame,
        )
        print(f"post wait ok={wait_res['ok']} reason={wait_res['reason']} elapsed={wait_res['elapsed']:.2f}s diffs_tail={wait_res['diffs'][-10:]}", flush=True)
        if wait_res["frame"] is not None:
            post_frame = wait_res["frame"]
            save_rgb_png(run_dir / f"jump_{jump_index:02d}_post_raw.png", post_frame)
        else:
            post_frame = None
        if not wait_res["ok"]:
            governor.emergency_stop("landing_wait_" + wait_res["reason"])
            exit_code = 10
            break
        post_win = wait_res["win"]
        post_res = attach_window(vision.analyze_frame(post_frame), post_win)
        print_perception(f"post{jump_index:02d}", post_res)
        save_rgb_png(ANNOTATED / f"{run_id}_jump_{jump_index:02d}_post_annotated.png", vision.annotate(post_frame, post_res))

        record = {"jump": jump_index, "score_before": current_score,
                  "target_distance_px": round(target_distance, 2), "aim_distance_px": round(aim_distance, 2),
                  "offset_px": round(offset_px, 2), "break_jump": break_jump,
                  "streak_before": center_streak, "direction": [round(direction[0], 4), round(direction[1], 4)],
                  "predicted_ms": round(predicted_ms, 2), "chosen_ms": round(chosen_ms, 2),
                  "actual_press_ms": round(action.duration_ms, 2), "post_phase": post_res.phase.value}
        upd = None
        if post_res.phase in (GamePhase.POPUP, GamePhase.MENU, GamePhase.GAME_OVER):
            obs = LandingObservation(valid=False, notes=f"terminal_phase:{post_res.phase.value}")
            record["landing"] = "terminal_phase"
        elif post_res.piece is not None:
            # 相机随棋子移动，不能用起跳前帧的目标坐标直接比较落地后帧。
            # 正确做法：在后帧定位棋子脚下支撑方块顶面中心，再把“棋子相对中心偏移”投影到原跳跃方向。
            support = vision.locate_support_block(post_frame, post_res.piece)
            if support is None:
                err = None
                valid = False
                obs = LandingObservation(valid=False, notes="support_block_not_found", piece_after=post_res.piece,
                                         confidence=post_res.piece.confidence)
                record["landing"] = "support_block_not_found"
                print("落点误差无法计算：未找到脚下支撑方块顶面。", flush=True)
            else:
                dx = post_res.piece.base.x - support.center.x
                dy = post_res.piece.base.y - support.center.y
                err = float(dx * direction[0] + dy * direction[1])
                along = float(target_distance + err)
                valid = bool(abs(err) <= governor.config.max_landing_error_px and post_res.piece.confidence >= governor.config.min_confidence)
                obs = LandingObservation(valid=valid, signed_error_px=err, piece_after=post_res.piece,
                                         notes="run_live_support_block_projection", confidence=post_res.piece.confidence)
                record.update({"support_center": [round(support.center.x, 2), round(support.center.y, 2)],
                               "support_confidence": round(support.confidence, 3),
                               "signed_error_px": round(err, 2), "along_px": round(along, 2), "landing_valid": valid})
                print(f"support_center=({support.center.x:.1f},{support.center.y:.1f}) landing error={err:+.2f}px (负=跳近, 正=跳远) along={along:.2f}px valid={valid}", flush=True)
                if valid:
                    upd = model.update(target_distance, action.duration_ms, err)
                    record["model_update"] = {"accepted": upd.accepted, "reason": upd.reason,
                                              "params": upd.model_params, "posterior_mean": model.posterior_mean.tolist()}
                    print(f"model update accepted={upd.accepted} reason={upd.reason} posterior_mean={model.posterior_mean.tolist()} samples={model.sample_count}", flush=True)
                    if upd.accepted:
                        save_model_state(model)
                        with SAMPLE_LOG_PATH.open("a", encoding="utf-8") as _f:
                            _f.write(json.dumps({"timestamp": time.time(), "run_id": run_id, "jump": jump_index,
                                                 "distance_px": target_distance, "press_ms": action.duration_ms,
                                                 "signed_error_px": err, "direction": direction,
                                                 "lead": "wall", "posterior_mean": model.posterior_mean.tolist()},
                                                ensure_ascii=False) + "\n")
        else:
            obs = LandingObservation(valid=False, notes="piece_after_missing")
            record["landing"] = "piece_after_missing"
        # 读取真实得分并更新连击计数（得分增量是中心命中的最可靠游戏反馈）
        new_score = score_ocr.read_score(post_frame)
        record["score_after"] = new_score
        # 特殊方块可能额外奖励 +5/+10/+15/+30，中心连击最高 +32，单跳总增量可到约 62；放宽到 100 以免把玩家自己的奖励分当 OCR 误读
        if new_score is None or new_score - current_score > 100:
            print(f"得分 OCR 异常：before={current_score} after={new_score}，停止等待人工检查。", flush=True)
            audit.write("score_ocr_failed", run_id=run_id, before=current_score, after=new_score)
            if governor.session_active:
                governor.emergency_stop("score_ocr_failed")
            exit_code = 15
            jumps.append(record)
            break
        score_decreased = new_score < current_score
        if score_decreased:
            # 实测游戏在跨过 1000 分附近且场上有特殊旗帜时会把显示得分回落到更低值（1019→999）。
            # 这是游戏自身行为，不是 OCR 错误；重新以当前显示分作为基准并保守清零连击。
            print(f"检测到游戏得分回落：{current_score} -> {new_score}，按新基准继续并清零连击。", flush=True)
            audit.write("score_decreased_by_game", run_id=run_id, before=current_score, after=new_score)
            delta_score = 0
            new_streak = 0
            center_hit = False
        else:
            delta_score = int(new_score - current_score)
            if delta_score == 1:
                new_streak = 0
                center_hit = False
            elif delta_score >= 2:
                # 奖励方块会在普通+1或中心连击分上叠加 5/10/15/20/30 等奖励。
                # 用“本次连击应得中心分 E + 可能奖励”与“普通1分+可能奖励”匹配真实得分增量。
                expected_center = min(2 * (center_streak + 1), 32)
                bonus_set = (0, 5, 10, 15, 20, 25, 30, 35, 40)
                if break_jump:
                    # 第16跳主动普通落地：匹配普通+奖励则清零；只有达到中心档 >=32 才说明打断失败
                    center_hit = bool(delta_score >= expected_center)
                else:
                    center_matches = any(delta_score == expected_center + b for b in bonus_set)
                    normal_matches = any(delta_score == 1 + b for b in bonus_set)
                    if center_matches:
                        center_hit = True
                    elif normal_matches:
                        center_hit = False
                    elif obs.signed_error_px is not None:
                        # 得分增量不在常见模式时，用几何误差辅助；边界附近保守按中心累计
                        center_hit = bool(abs(float(obs.signed_error_px)) <= 7.5 or delta_score % 2 == 0)
                    else:
                        center_hit = True
                if center_hit:
                    new_streak = center_streak + 1
                else:
                    new_streak = 0
            else:
                new_streak = center_streak
                center_hit = False
        record.update({"score_after": int(new_score), "delta_score": int(delta_score),
                       "center_hit": center_hit, "streak_after": int(new_streak)})
        print(f"score {current_score}->{new_score} (+{delta_score}) center_hit={center_hit} streak={center_streak}->{new_streak} break_jump={break_jump}", flush=True)
        # 先持久化真实得分/连击计数，再做超限检查，确保任何异常退出后计数不被旧状态覆盖
        current_score = int(new_score)
        center_streak = int(new_streak)
        save_combo_state(current_score, center_streak, run_id)
        if center_hit and new_streak > MAX_CENTER_STREAK:
            print(f"警告：连续中心命中达到 {new_streak} 超过上限 {MAX_CENTER_STREAK}，立即急停。", flush=True)
            audit.write("center_streak_limit_exceeded", run_id=run_id, streak=new_streak)
            governor.emergency_stop("center_streak_limit_exceeded")
            exit_code = 16
            jumps.append(record)
            break
        if new_score >= SHORT_TERM_GOAL and current_score < SHORT_TERM_GOAL:
            print(f"SHORT_TERM_GOAL_REACHED score={new_score} >= {SHORT_TERM_GOAL}（不自动收手，继续冲高）", flush=True)
            audit.write("short_term_goal_reached", run_id=run_id, score=new_score, goal=SHORT_TERM_GOAL)
            record["short_term_goal_reached"] = True
        governor.update_score(current_score)
        # 得分增长且下一目标已出现 => 即使特殊方块纹理导致支撑块/误差测不出，也可安全继续（跳过本次模型更新）
        terminal_phase = post_res.phase in (GamePhase.POPUP, GamePhase.MENU, GamePhase.GAME_OVER)
        can_continue = bool((not terminal_phase) and post_res.phase is GamePhase.READY
                            and post_res.piece is not None and (delta_score >= 1 or score_decreased))
        gov_obs = obs
        if can_continue and not obs.valid:
            gov_obs = LandingObservation(valid=True, signed_error_px=obs.signed_error_px,
                                         piece_after=post_res.piece, notes="score_and_next_target_confirmed",
                                         confidence=post_res.piece.confidence)
            record["continued_by_score_without_error_measurement"] = True
        if governor.session_active:
            governor.record_landing(gov_obs)
        audit.write("landing_observed", run_id=run_id, **record)
        jumps.append(record)

        if terminal_phase:
            print(f"落点后画面为 {post_res.phase.value}，结束并保存现场。", flush=True)
            if governor.session_active:
                governor.emergency_stop("post_terminal_phase:" + post_res.phase.value)
            exit_code = 12
            break
        if not can_continue:
            print("落点未得到得分增长与下一目标同时确认，停止等待人工检查下一次画面。", flush=True)
            if governor.session_active:
                governor.emergency_stop("landing_observation_invalid")
            exit_code = 13
            break
        if governor.stop_reason is not safety.StopReason.NONE or not governor.session_active:
            print(f"会话停止：{governor.stop_reason.value}", flush=True)
            break
        if jump_index >= args.max_jumps:
            print(f"已完成 {jump_index} 跳，结束本次会话。", flush=True)
            break
        if post_res.phase is not GamePhase.READY:
            print("落点后未识别到下一目标/READY，停止等待检查。", flush=True)
            if governor.session_active:
                governor.emergency_stop("post_not_ready")
            exit_code = 13
            break
        current_res = post_res
        current_frame = post_frame
        # 小步间隔由事件驱动：稳定帧刚出现就立即进入下一跳，成熟阶段可把 post_wait 设为更小
        if args.post_wait > 0.25:
            time.sleep(max(0.0, 0.25 - 0.07))

    summary = {
        "run_id": run_id, "live": True, "max_jumps": args.max_jumps,
        "completed_jumps": jump_index, "jumps": jumps, "final_score": current_score,
        "center_streak": center_streak, "short_term_goal": SHORT_TERM_GOAL,
        "center_streak_break_limit": MAX_CENTER_STREAK,
        "governor_stop_reason": governor.stop_reason.value, "exit_code": exit_code,
        "final_posterior_mean": model.posterior_mean.tolist(), "samples": model.sample_count,
        "log": str(audit_path), "run_dir": str(run_dir),
    }
    if exit_code != 0 and exit_code != 9:
        try:
            case_path = failure_lab.collect_failure(
                run_dir=run_dir, exit_code=exit_code, reason=governor.stop_reason.value,
                plan_context=last_plan_context, last_jump=jumps[-1] if jumps else None,
                final_score=current_score, completed_jumps=jump_index,
            )
            summary["failure_record"] = case_path.relative_to(ROOT).as_posix()
            print(f"failure_record={summary['failure_record']}", flush=True)
        except Exception as exc:
            print(f"失败案例归档异常（不影响本次停止状态）：{type(exc).__name__}: {exc}", flush=True)
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"SUMMARY completed_jumps={jump_index} stop_reason={governor.stop_reason.value} samples={model.sample_count} posterior={model.posterior_mean.tolist()}", flush=True)
    print(f"run_dir={run_dir}", flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
