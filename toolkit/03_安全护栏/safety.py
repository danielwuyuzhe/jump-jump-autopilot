"""独立于视觉与执行器的运行护栏，不读取屏幕，也不发送输入事件。"""
from __future__ import annotations

import json
import math
import sys
import time
import uuid
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Callable, Optional

# 共享契约只读引用，兼容直接从本子项目运行测试。
_CONTRACTS_DIR = Path(__file__).resolve().parents[1] / "00_总控台" / "contracts"
if str(_CONTRACTS_DIR) not in sys.path:
    sys.path.insert(0, str(_CONTRACTS_DIR))

from jump_contracts import (  # noqa: E402
    ActionResult,
    GamePhase,
    JumpPlan,
    LandingObservation,
    PerceptionResult,
    Point,
    Rect,
    RunMode,
    SafetyDecision,
    SessionBudget,
    StopReason,
)


class RunState(str, Enum):
    IDLE = "idle"
    DRY_RUN = "dry_run"
    ARMED = "armed"
    RUNNING = "running"
    STOPPING = "stopping"
    STOPPED = "stopped"


@dataclass(frozen=True)
class ScreenBounds:
    """桌面逻辑像素边界，支持多显示器的非零或负原点。"""

    left: int
    top: int
    width: int
    height: int

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("屏幕边界宽高必须为正数")

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height

    def contains(self, rect: Rect) -> bool:
        return (
            rect.width > 0
            and rect.height > 0
            and rect.left >= self.left
            and rect.top >= self.top
            and rect.right <= self.right
            and rect.bottom <= self.bottom
        )


@dataclass(frozen=True)
class SafetyConfig:
    min_confidence: float = 0.65
    press_margin_px: int = 8
    hard_max_press_ms: float = 2000.0
    consecutive_low_confidence_limit: int = 2
    consecutive_landing_failure_limit: int = 2
    max_landing_error_px: float = 80.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.min_confidence <= 1.0:
            raise ValueError("置信度阈值必须位于 0..1")
        if self.press_margin_px < 0:
            raise ValueError("按压边距不能为负数")
        if not math.isfinite(self.hard_max_press_ms) or self.hard_max_press_ms <= 0:
            raise ValueError("按压硬上限必须为正数")
        if self.consecutive_low_confidence_limit < 1:
            raise ValueError("连续低置信次数至少为 1")
        if self.consecutive_landing_failure_limit < 1:
            raise ValueError("连续落点失败次数至少为 1")
        if not math.isfinite(self.max_landing_error_px) or self.max_landing_error_px <= 0:
            raise ValueError("异常落点误差阈值必须为正数")


_BUDGET_PRESETS = {
    "practice": SessionBudget(max_jumps=30, max_seconds=8 * 60, target_score=None),
    "standard": SessionBudget(max_jumps=100, max_seconds=20 * 60, target_score=None),
    "challenge": SessionBudget(max_jumps=500, max_seconds=60 * 60, target_score=None),
}
_PROFILE_ALIASES = {
    "练习": "practice",
    "标准": "standard",
    "挑战": "challenge",
    "practice": "practice",
    "standard": "standard",
    "challenge": "challenge",
}


def budget_for_profile(profile: str = "练习") -> SessionBudget:
    """返回独立预算对象，调用方修改档位不会影响其他会话。"""
    normalized = profile.strip().removesuffix("档").lower()
    try:
        preset = _BUDGET_PRESETS[_PROFILE_ALIASES[normalized]]
    except KeyError as exc:
        raise ValueError(f"未知预算档位: {profile}") from exc
    return SessionBudget(**asdict(preset))


def _json_safe(value):
    """把枚举和非有限浮点数转换为严格 JSON 可表示的值。"""
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


class AuditLogger:
    """UTF-8 JSONL 追加日志，默认只写本子项目目录。"""

    def __init__(
        self,
        path: Optional[str | Path] = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.path = Path(path) if path is not None else Path(__file__).parent / "logs" / "safety.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._clock = clock

    def write(self, event: str, **fields) -> None:
        record = {"timestamp": self._clock(), "event": event, **fields}
        line = json.dumps(
            _json_safe(record), ensure_ascii=False, sort_keys=True, allow_nan=False
        )
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")


class SafetyGovernor:
    """会话级实跳授权总闸；每次实跳由总控启动，会话内无需逐跳授权。"""

    def __init__(
        self,
        config: Optional[SafetyConfig] = None,
        audit: Optional[AuditLogger] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config or SafetyConfig()
        self.audit = audit or AuditLogger()
        self._clock = clock
        self._state = RunState.DRY_RUN
        self._mode = RunMode.DRY_RUN
        self._session_active = False
        self._session_id: Optional[str] = None
        self._budget = SessionBudget()
        self._started_at: Optional[float] = None
        self._jumps_completed = 0
        self._current_score: Optional[int] = None
        self._low_confidence_count = 0
        self._landing_failure_count = 0
        self._stop_reason = StopReason.NONE

    @property
    def state(self) -> RunState:
        return self._state

    @property
    def mode(self) -> RunMode:
        return self._mode

    @property
    def stop_reason(self) -> StopReason:
        return self._stop_reason

    @property
    def session_active(self) -> bool:
        return self._session_active

    @property
    def jumps_completed(self) -> int:
        return self._jumps_completed

    @property
    def budget(self) -> SessionBudget:
        return self._budget

    def _write(self, event: str, **fields) -> None:
        self.audit.write(
            event,
            session_id=self._session_id,
            state=self._state,
            mode=self._mode,
            **fields,
        )

    def start_session(
        self,
        mode: RunMode = RunMode.DRY_RUN,
        profile: str = "练习",
        budget: Optional[SessionBudget] = None,
    ) -> None:
        """启动新会话；传入 ARMED 即代表用户明确批准本次实跳。"""
        if self._session_active:
            raise RuntimeError("当前会话尚未停止")
        if mode not in (RunMode.DRY_RUN, RunMode.ARMED):
            raise ValueError("会话模式只支持 DRY_RUN 或 ARMED")
        resolved_budget = budget if budget is not None else budget_for_profile(profile)
        self._validate_budget(resolved_budget)

        self._session_id = uuid.uuid4().hex
        self._mode = mode
        self._state = RunState.ARMED if mode is RunMode.ARMED else RunState.DRY_RUN
        self._session_active = True
        self._budget = SessionBudget(**asdict(resolved_budget))
        self._started_at = self._clock()
        self._jumps_completed = 0
        self._current_score = None
        self._low_confidence_count = 0
        self._landing_failure_count = 0
        self._stop_reason = StopReason.NONE
        self._write("session_start", profile=profile, budget=asdict(self._budget))

    @staticmethod
    def _validate_budget(budget: SessionBudget) -> None:
        if budget.max_jumps is not None and budget.max_jumps <= 0:
            raise ValueError("跳数预算必须为正数或 None")
        if budget.max_seconds is not None and (
            not math.isfinite(budget.max_seconds) or budget.max_seconds <= 0
        ):
            raise ValueError("时长预算必须为正数或 None")
        if budget.target_score is not None and budget.target_score <= 0:
            raise ValueError("目标分数必须为正数或 None")

    def arm(self) -> None:
        """把已启动的干跑会话显式切换为实跳，不自动开始新会话。"""
        if not self._session_active or self._state is not RunState.DRY_RUN:
            raise RuntimeError("只有进行中的干跑会话可以武装")
        self._mode = RunMode.ARMED
        self._state = RunState.ARMED
        self._write("mode_changed", previous_mode=RunMode.DRY_RUN)

    def _stop(
        self,
        reason: StopReason,
        *,
        event: str = "session_stop",
        detail: str = "",
        force: bool = False,
    ) -> None:
        if self._state is RunState.STOPPED and not force:
            return
        previous_state = self._state
        previous_mode = self._mode
        self._state = RunState.STOPPING
        self._stop_reason = reason
        self._session_active = False
        self._state = RunState.STOPPED
        self._mode = RunMode.DRY_RUN
        self._write(
            event,
            reason=reason,
            detail=detail,
            previous_state=previous_state,
            previous_mode=previous_mode,
            jumps_completed=self._jumps_completed,
            score=self._current_score,
        )

    def emergency_stop(self, reason: str = "user") -> None:
        """用户急停/执行器致命错误入口；即使已因预算停止也强制记录急停原因。"""
        self._stop(StopReason.USER, event="emergency_stop", detail=reason, force=True)

    def _decision(
        self,
        allowed: bool,
        reason: str,
        *,
        stop_reason: StopReason = StopReason.NONE,
        **details,
    ) -> SafetyDecision:
        decision = SafetyDecision(
            allowed=allowed,
            reason=reason,
            stop=stop_reason is not StopReason.NONE,
            stop_reason=stop_reason,
            checked_at=self._clock(),
        )
        self._write("action_decision", decision=asdict(decision), **details)
        return decision

    def _budget_stop_reason(self, now: float) -> StopReason:
        if self._budget.max_jumps is not None and self._jumps_completed >= self._budget.max_jumps:
            return StopReason.BUDGET_JUMP_LIMIT
        if (
            self._budget.max_seconds is not None
            and self._started_at is not None
            and now - self._started_at >= self._budget.max_seconds
        ):
            return StopReason.BUDGET_TIME_LIMIT
        if (
            self._budget.target_score is not None
            and self._current_score is not None
            and self._current_score >= self._budget.target_score
        ):
            return StopReason.GOAL_REACHED
        return StopReason.NONE

    def approve(
        self,
        perception: PerceptionResult,
        plan: JumpPlan,
        press_point: Point,
        *,
        screen_bounds: ScreenBounds,
        window_focused: bool = True,
    ) -> SafetyDecision:
        """审批一次真实按压；干跑和未武装会话始终返回不允许。"""
        details = {
            "phase": perception.phase,
            "confidence": perception.overall_confidence(),
            "predicted_press_ms": plan.predicted_press_ms,
        }
        if not self._session_active:
            stopped = self._state is RunState.STOPPED
            return self._decision(
                False,
                "session_not_active",
                stop_reason=self._stop_reason if stopped else StopReason.NONE,
                **details,
            )

        budget_reason = self._budget_stop_reason(self._clock())
        if budget_reason is not StopReason.NONE:
            self._stop(budget_reason)
            return self._decision(False, budget_reason.value, stop_reason=budget_reason, **details)

        if self._mode is RunMode.DRY_RUN or self._state is RunState.DRY_RUN:
            return self._decision(False, "dry_run", **details)
        if self._state not in (RunState.ARMED, RunState.RUNNING):
            return self._decision(False, "state_not_actionable", **details)

        terminal_phases = {
            GamePhase.GAME_OVER: StopReason.GAME_OVER,
            GamePhase.POPUP: StopReason.POPUP,
            GamePhase.UNKNOWN: StopReason.LOW_CONFIDENCE,
        }
        if perception.phase in terminal_phases:
            reason = terminal_phases[perception.phase]
            self._stop(reason)
            return self._decision(False, perception.phase.value, stop_reason=reason, **details)
        if perception.phase is not GamePhase.READY:
            return self._decision(False, "phase_not_ready", **details)
        if not window_focused:
            self._stop(StopReason.LOST_FOCUS)
            return self._decision(
                False, "window_lost_focus", stop_reason=StopReason.LOST_FOCUS, **details
            )
        if perception.window is None or not isinstance(perception.window.rect, Rect):
            self._stop(StopReason.WINDOW_NOT_FOUND)
            return self._decision(
                False, "window_rect_missing", stop_reason=StopReason.WINDOW_NOT_FOUND, **details
            )
        rect = perception.window.rect
        if not screen_bounds.contains(rect):
            self._stop(StopReason.OUT_OF_BOUNDS)
            return self._decision(
                False, "window_outside_screen", stop_reason=StopReason.OUT_OF_BOUNDS, **details
            )
        if (
            not math.isfinite(press_point.x)
            or not math.isfinite(press_point.y)
            or rect.width <= 2 * self.config.press_margin_px
            or rect.height <= 2 * self.config.press_margin_px
            or not rect.contains(press_point, self.config.press_margin_px)
        ):
            self._stop(StopReason.OUT_OF_BOUNDS)
            return self._decision(
                False, "press_point_outside_window", stop_reason=StopReason.OUT_OF_BOUNDS, **details
            )

        confidence = perception.overall_confidence()
        if not math.isfinite(confidence) or not self.config.min_confidence <= confidence <= 1.0:
            return self._decision(False, "low_confidence", **details)
        press_ms = plan.predicted_press_ms
        if not math.isfinite(press_ms) or press_ms <= 0:
            return self._decision(False, "invalid_press_duration", **details)
        if press_ms > self.config.hard_max_press_ms:
            self._stop(StopReason.ACTION_TIMEOUT)
            return self._decision(
                False, "press_duration_above_hard_limit", stop_reason=StopReason.ACTION_TIMEOUT, **details
            )

        self._state = RunState.RUNNING
        return self._decision(True, "allowed", **details)

    def observe(self, result: PerceptionResult) -> None:
        """每帧最多调用一次；单次 READY 低置信可重试，连续异常才熔断。"""
        if not self._session_active:
            return
        if result.phase is GamePhase.GAME_OVER:
            self._stop(StopReason.GAME_OVER)
            return
        if result.phase is GamePhase.POPUP:
            self._stop(StopReason.POPUP)
            return
        if result.phase is GamePhase.UNKNOWN:
            self._stop(StopReason.LOW_CONFIDENCE, detail="unknown_phase")
            return
        if result.phase is not GamePhase.READY:
            return

        confidence = result.overall_confidence()
        if math.isfinite(confidence) and self.config.min_confidence <= confidence <= 1.0:
            self._low_confidence_count = 0
            return
        self._low_confidence_count += 1
        self._write(
            "observation_rejected",
            reason="low_confidence",
            consecutive_count=self._low_confidence_count,
            confidence=confidence,
        )
        if self._low_confidence_count >= self.config.consecutive_low_confidence_limit:
            self._stop(StopReason.LOW_CONFIDENCE)

    def record_landing(self, observation: LandingObservation) -> None:
        """累计落点失败；有效且高置信的落点会清零连续失败计数。"""
        if not self._session_active:
            return
        error = observation.signed_error_px
        abnormal_error = error is not None and (
            not math.isfinite(error) or abs(error) > self.config.max_landing_error_px
        )
        failed = (
            not observation.valid
            or not math.isfinite(observation.confidence)
            or observation.confidence < self.config.min_confidence
            or abnormal_error
        )
        if not failed:
            self._landing_failure_count = 0
            return

        self._landing_failure_count += 1
        self._write(
            "observation_rejected",
            reason="abnormal_landing" if abnormal_error else "landing_not_valid",
            consecutive_count=self._landing_failure_count,
            signed_error_px=error,
            confidence=observation.confidence,
        )
        if self._landing_failure_count >= self.config.consecutive_landing_failure_limit:
            reason = StopReason.OUT_OF_BOUNDS if abnormal_error else StopReason.LOW_CONFIDENCE
            self._stop(reason)

    def record_action_result(self, result: ActionResult) -> None:
        """统计已发生的真实跳跃，并复查执行器是否违反按压硬上限。"""
        self._write(
            "action_result",
            executed=result.executed,
            duration_ms=result.duration_ms,
            error=result.error,
        )
        if not result.executed or not self._session_active:
            return
        self._jumps_completed += 1
        if (
            not math.isfinite(result.duration_ms)
            or result.duration_ms <= 0
            or result.duration_ms > self.config.hard_max_press_ms
        ):
            self._stop(StopReason.ACTION_TIMEOUT, detail="executor_duration_invalid")
            return
        reason = self._budget_stop_reason(self._clock())
        if reason is not StopReason.NONE:
            self._stop(reason)

    def update_score(self, score: int) -> None:
        """由总控传入已核实的当前分数，达到可选目标后结束会话。"""
        if score < 0:
            raise ValueError("分数不能为负数")
        self._current_score = score
        self._write("score_updated", score=score)
        if self._session_active:
            reason = self._budget_stop_reason(self._clock())
            if reason is not StopReason.NONE:
                self._stop(reason)
