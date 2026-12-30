"""跳一跳自动操作项目 · 跨子项目共享数据契约。

只由总控台维护；各子项目只读引用，不直接修改本文件。
坐标约定：除特别注明外，所有坐标都是相对于游戏窗口截图的像素坐标，原点在左上角。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional, Protocol, runtime_checkable


class GamePhase(str, Enum):
    UNKNOWN = "unknown"      # 看不清或尚未判断
    MENU = "menu"            # 游戏首页、菜单、暂停等非对局画面
    READY = "ready"          # 棋子稳定站立，可以起跳
    MOVING = "moving"        # 已松开鼠标，棋子在飞行或落地动画中
    SETTLED = "settled"      # 刚落地，等待判定结果
    GAME_OVER = "game_over"  # 对局结束
    POPUP = "popup"          # 任何非游戏预期的弹窗、更新、安全提示等


class RunMode(str, Enum):
    DRY_RUN = "dry_run"      # 只观察、只计算，不发送任何鼠标按键
    ARMED = "armed"          # 用户明确批准本次实跳后，允许真实按压


class StopReason(str, Enum):
    NONE = "none"
    USER = "user"
    BUDGET_JUMP_LIMIT = "budget_jump_limit"
    BUDGET_TIME_LIMIT = "budget_time_limit"
    GOAL_REACHED = "goal_reached"
    GAME_OVER = "game_over"
    POPUP = "popup"
    WINDOW_NOT_FOUND = "window_not_found"
    LOST_FOCUS = "lost_focus"
    LOW_CONFIDENCE = "low_confidence"
    OUT_OF_BOUNDS = "out_of_bounds"
    ACTION_TIMEOUT = "action_timeout"
    INTERNAL_ERROR = "internal_error"


@dataclass(frozen=True)
class Point:
    x: float
    y: float

    def as_tuple(self) -> tuple[float, float]:
        return (self.x, self.y)


@dataclass(frozen=True)
class Rect:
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

    def contains(self, p: Point, margin: int = 0) -> bool:
        return (self.left + margin <= p.x <= self.right - margin
                and self.top + margin <= p.y <= self.bottom - margin)

    def clamp_point(self, p: Point, margin: int = 0) -> Point:
        if self.width <= 2 * margin or self.height <= 2 * margin:
            raise ValueError("rect too small for margin")
        return Point(
            min(max(p.x, self.left + margin), self.right - margin),
            min(max(p.y, self.top + margin), self.bottom - margin),
        )


@dataclass
class WindowInfo:
    rect: Rect                      # 游戏窗口在屏幕上的绝对矩形
    title: str = ""
    confidence: float = 1.0
    handle: Optional[int] = None


@dataclass
class PieceDetection:
    base: Point                     # 棋子底面中心（瞄准与计距的参考点）
    confidence: float               # 0..1
    bbox: Optional[Rect] = None     # 棋子包围盒（截图坐标），可为空
    method: str = ""


@dataclass
class TargetDetection:
    center: Point                   # 目标落点中心（方块顶面/白点中心）
    confidence: float               # 0..1
    kind: str = "unknown"           # normal / white_dot / special 等
    bbox: Optional[Rect] = None
    method: str = ""


@dataclass
class PerceptionResult:
    phase: GamePhase = GamePhase.UNKNOWN
    timestamp: float = 0.0          # time.time()
    frame_shape: tuple[int, int] = (0, 0)   # (height, width)
    window: Optional[WindowInfo] = None
    piece: Optional[PieceDetection] = None
    target: Optional[TargetDetection] = None
    phase_confidence: float = 0.0
    reasons: list[str] = field(default_factory=list)
    debug: dict[str, Any] = field(default_factory=dict)

    @property
    def ready(self) -> bool:
        return (self.phase is GamePhase.READY
                and self.piece is not None
                and self.target is not None)

    def overall_confidence(self, for_learning: bool = False) -> float:
        """整体置信度。学习更新建议使用更严格阈值，由调用方判断。"""
        if not self.ready:
            return 0.0
        return min(self.phase_confidence, self.piece.confidence, self.target.confidence)


@dataclass
class JumpPlan:
    distance_px: float              # 棋子底面中心到目标中心的像素欧氏距离
    direction: tuple[float, float]  # 从棋子指向目标的单位向量 (dx, dy)
    predicted_press_ms: float       # 模型预测的按压毫秒数
    model_confidence: float         # 0..1，当前模型对本次预测的置信程度
    piece_base: Optional[Point] = None
    target_center: Optional[Point] = None


@dataclass
class ActionResult:
    executed: bool                  # 是否实际发送了鼠标按下/松开
    duration_ms: float = 0.0        # 实际按住时长（高精度计时）
    press_point: Optional[Point] = None   # 屏幕绝对坐标
    started_at: float = 0.0         # time.perf_counter()
    ended_at: float = 0.0
    error: str = ""


@dataclass
class LandingObservation:
    valid: bool                     # 本帧是否成功用于误差观测
    signed_error_px: Optional[float] = None
    # 沿“起跳前棋子 → 目标中心”方向的落点误差：
    # 正值 = 跳过头（越过目标），负值 = 跳近了（未到目标）
    piece_after: Optional[PieceDetection] = None
    notes: str = ""
    confidence: float = 0.0


@dataclass
class Sample:
    distance_px: float
    press_ms: float


@dataclass
class UpdateReport:
    accepted: bool
    reason: str = ""
    model_params: dict[str, float] = field(default_factory=dict)
    residual_px: Optional[float] = None


@dataclass
class SafetyDecision:
    allowed: bool
    reason: str
    stop: bool = False
    stop_reason: StopReason = StopReason.NONE
    checked_at: float = 0.0


@dataclass
class SessionBudget:
    max_jumps: Optional[int] = None
    max_seconds: Optional[float] = None
    target_score: Optional[int] = None


@runtime_checkable
class Perceiver(Protocol):
    def observe(self, frame: Any, timestamp: float = 0.0) -> PerceptionResult:
        ...


@runtime_checkable
class PressModel(Protocol):
    def predict_ms(self, distance_px: float) -> float:
        ...

    def update(self, sample: Sample, signed_error_px: float) -> UpdateReport:
        ...
