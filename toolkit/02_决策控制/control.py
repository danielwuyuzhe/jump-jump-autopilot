"""S2 决策控制：跳跃几何、U-BAC 贝叶斯标定与按压执行器。

本模块在导入时不会加载 pyautogui；只有构造真实按压执行器且未注入后端时才会惰性导入。
"""
from __future__ import annotations

import math
import random
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol, overload, runtime_checkable

import numpy as np

_CONTRACTS_DIR = Path(__file__).resolve().parents[1] / "00_总控台" / "contracts"
if str(_CONTRACTS_DIR) not in sys.path:
    sys.path.insert(0, str(_CONTRACTS_DIR))

from jump_contracts import ActionResult, Point, Rect, Sample, UpdateReport


class _XYPoint(Protocol):
    x: float
    y: float


PointInput = _XYPoint | tuple[float, float] | list[float]


def _to_xy(point: PointInput) -> tuple[float, float]:
    """读取带 x/y 的对象（含共享契约 Point）或二元序列，并校验为有限坐标。"""
    if hasattr(point, "x") and hasattr(point, "y"):
        raw_x, raw_y = point.x, point.y
    else:
        try:
            if len(point) != 2:  # type: ignore[arg-type]
                raise ValueError("坐标序列长度必须为 2")
            raw_x, raw_y = point[0], point[1]  # type: ignore[index]
        except TypeError as exc:
            raise TypeError("坐标应为带 x/y 的对象或二元序列") from exc
    try:
        x, y = float(raw_x), float(raw_y)
    except (TypeError, ValueError) as exc:
        raise TypeError("坐标必须为数值") from exc
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError("坐标必须为有限数")
    return x, y


def plan_jump(
    piece_base: PointInput, target_center: PointInput
) -> tuple[float, tuple[float, float]]:
    """返回棋子底面到目标中心的欧氏距离及单位方向向量 (ux, uy)。"""
    px, py = _to_xy(piece_base)
    tx, ty = _to_xy(target_center)
    dx, dy = tx - px, ty - py
    distance = math.hypot(dx, dy)
    if not math.isfinite(distance) or distance <= 0.0:
        raise ValueError("起跳点与目标点重合或距离无效，无法规划跳跃方向")
    return float(distance), (dx / distance, dy / distance)


def compute_landing_error(
    piece_before: PointInput,
    target_center: PointInput,
    piece_after: PointInput,
) -> tuple[float, float]:
    """计算沿原跳跃方向的落点有符号误差与实际前进距离。

    设起跳前棋子底面为 P，目标中心为 T，落地后棋子底面为 Q，
    原跳跃方向单位向量 u = (T - P) / ||T - P||。
    - signed_error_px = (Q - T) · u：正值表示越过目标（跳远），负值表示未到（跳近）。
    - along_distance_px = (Q - P) · u：从起跳到落地的沿方向前进距离，
      等于 ||T - P|| + signed_error_px，侧向偏移不参与投影。
    """
    bx, by = _to_xy(piece_before)
    tx, ty = _to_xy(target_center)
    ax, ay = _to_xy(piece_after)
    _distance, (ux, uy) = plan_jump((bx, by), (tx, ty))
    signed_error = (ax - tx) * ux + (ay - ty) * uy
    along_distance = (ax - bx) * ux + (ay - by) * uy
    if not (math.isfinite(signed_error) and math.isfinite(along_distance)):
        raise ValueError("落点投影超出数值范围")
    return float(signed_error), float(along_distance)


_NUMERIC_MIN_PRESS_MS = 0.1  # 仅作数值正值保护，不是操作死区


@dataclass(frozen=True)
class PressModelConfig:
    """U-BAC 配置；时间字段除特别注明外单位均为毫秒。"""

    prior_mean: tuple[float, float] = (0.0, 2.0)
    prior_cov: tuple[tuple[float, float], tuple[float, float]] = (
        (150.0**2, 0.0),
        (0.0, 1.8**2),
    )
    observation_noise_ms: float = 8.0  # 观测噪声标准差 sigma
    outlier_sigma: float = 4.0
    max_residual_ms: float = 500.0
    max_update_mahalanobis: float = 2.0
    exploration_enabled: bool = True
    exploration_gain: float = 0.08
    max_exploration_ms: float = 2.0
    exploration_std_floor_ms: float = 1.0
    max_press_ms: float = 2000.0

    def __post_init__(self) -> None:
        mean = np.asarray(self.prior_mean, dtype=float)
        cov = np.asarray(self.prior_cov, dtype=float)
        if mean.shape != (2,) or not np.all(np.isfinite(mean)):
            raise ValueError("prior_mean 必须是两个有限数")
        if cov.shape != (2, 2) or not np.all(np.isfinite(cov)):
            raise ValueError("prior_cov 必须是 2x2 有限矩阵")
        if not np.allclose(cov, cov.T, rtol=0.0, atol=1e-9):
            raise ValueError("prior_cov 必须对称")
        if float(np.linalg.eigvalsh(cov)[0]) <= 0.0:
            raise ValueError("prior_cov 必须正定")

        for name in (
            "observation_noise_ms",
            "outlier_sigma",
            "max_residual_ms",
            "max_update_mahalanobis",
            "max_press_ms",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} 必须为有限正数")
        if self.max_press_ms <= _NUMERIC_MIN_PRESS_MS:
            raise ValueError("max_press_ms 必须大于数值正值下限")
        for name in ("exploration_gain", "max_exploration_ms", "exploration_std_floor_ms"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} 必须为有限非负数")


class UBACModel:
    """递归贝叶斯线性回归 U-BAC：press_ms = w0 + w1 * actual_distance。

    后验为 N(m, P)。观测使用经过落地误差修正的实际位移
    actual = distance_px + signed_error_px，目标变量为实际按压时长 press_ms。
    """

    def __init__(
        self,
        config: PressModelConfig | None = None,
        *,
        rng: random.Random | Any | None = None,
    ) -> None:
        self.config = config or PressModelConfig()
        self._prior_mean = np.asarray(self.config.prior_mean, dtype=float).copy()
        self._prior_cov = np.asarray(self.config.prior_cov, dtype=float).copy()
        self._prior_cov = 0.5 * (self._prior_cov + self._prior_cov.T)
        self._noise_var = float(self.config.observation_noise_ms) ** 2
        self._rng = rng if rng is not None else random.Random()
        self.reset()

    @property
    def posterior_mean(self) -> np.ndarray:
        return self._mean.copy()

    @property
    def posterior_covariance(self) -> np.ndarray:
        return self._cov.copy()

    @property
    def sample_count(self) -> int:
        return self._sample_count

    def reset(self) -> None:
        """恢复到初始先验，并清空已吸收样本数。"""
        self._mean = self._prior_mean.copy()
        self._cov = self._prior_cov.copy()
        self._sample_count = 0
        self.exploration_enabled = bool(self.config.exploration_enabled)

    def restart(self) -> None:
        self.reset()

    def set_exploration(self, enabled: bool) -> None:
        """运行时开启或关闭主动探测扰动。"""
        self.exploration_enabled = bool(enabled)

    @staticmethod
    def _validate_distance(distance_px: float, *, strictly_positive: bool) -> float:
        try:
            distance = float(distance_px)
        except (TypeError, ValueError) as exc:
            raise ValueError("distance_px 必须为数值") from exc
        if not math.isfinite(distance):
            raise ValueError("distance_px 必须为有限数")
        if strictly_positive and distance <= 0.0:
            raise ValueError("distance_px 必须为正数")
        if not strictly_positive and distance < 0.0:
            raise ValueError("distance_px 不能为负数")
        return distance

    def _clamp_press(self, value_ms: float) -> float:
        value = float(value_ms)
        if math.isnan(value):
            return _NUMERIC_MIN_PRESS_MS
        return float(np.clip(value, _NUMERIC_MIN_PRESS_MS, self.config.max_press_ms))

    def predict_with_uncertainty(self, distance_px: float) -> tuple[float, float]:
        """返回 (预测均值, 模型参数标准差 sqrt(phi^T P phi))。

        该标准差描述模型本身对按压均值的不确定性，不含不可约观测噪声；
        异常门控与预测分布计算会额外加入 observation_noise_ms^2。
        """
        distance = self._validate_distance(distance_px, strictly_positive=False)
        phi = np.array([1.0, distance], dtype=float)
        raw_mean = float(phi @ self._mean)
        variance = float(phi @ self._cov @ phi)
        return self._clamp_press(raw_mean), math.sqrt(max(variance, 0.0))

    def predict_ms(self, distance_px: float) -> float:
        """返回预测按压毫秒数，并限制为正数且不超过配置的软上限。"""
        return self.predict_with_uncertainty(distance_px)[0]

    def _make_report(
        self,
        accepted: bool,
        reason: str,
        residual_px: float | None = None,
        **diagnostics: float,
    ) -> UpdateReport:
        params: dict[str, float] = {
            "w0": float(self._mean[0]),
            "w1": float(self._mean[1]),
            "sample_count": float(self._sample_count),
        }
        params.update({key: float(value) for key, value in diagnostics.items()})
        return UpdateReport(
            accepted=accepted,
            reason=reason,
            model_params=params,
            residual_px=residual_px,
        )

    @overload
    def update(
        self, distance_px: float, press_ms: float, signed_error_px: float
    ) -> UpdateReport: ...

    @overload
    def update(
        self, distance_px: Sample, press_ms: float, signed_error_px: None = None
    ) -> UpdateReport: ...

    def update(
        self,
        distance_px: float | Sample,
        press_ms: float | None = None,
        signed_error_px: float | None = None,
    ) -> UpdateReport:
        """吸收一次观测，返回是否接受及原因。

        支持两种调用形式：
        - update(distance_px, press_ms, signed_error_px)
        - update(Sample(distance_px, press_ms), signed_error_px)（共享契约形式）
        """
        if isinstance(distance_px, Sample):
            if signed_error_px is not None:
                raise TypeError("Sample 形式调用只需 sample 与 signed_error_px")
            if press_ms is None:
                raise TypeError("Sample 形式调用缺少 signed_error_px")
            raw_distance: Any = distance_px.distance_px
            raw_press: Any = distance_px.press_ms
            raw_signed: Any = press_ms
        else:
            if press_ms is None or signed_error_px is None:
                raise TypeError(
                    "update 需要 (distance_px, press_ms, signed_error_px) "
                    "或 (Sample, signed_error_px)"
                )
            raw_distance, raw_press, raw_signed = distance_px, press_ms, signed_error_px

        try:
            distance = float(raw_distance)
            press = float(raw_press)
            signed_error = float(raw_signed)
        except (TypeError, ValueError):
            return self._make_report(False, "invalid_sample")
        if not (math.isfinite(distance) and math.isfinite(press) and math.isfinite(signed_error)):
            return self._make_report(False, "non_finite")
        if distance <= 0.0:
            return self._make_report(False, "invalid_distance", signed_error)
        if press <= 0.0:
            return self._make_report(False, "invalid_press", signed_error)

        actual_distance = distance + signed_error
        if not math.isfinite(actual_distance):
            return self._make_report(False, "non_finite", signed_error)
        if actual_distance <= 0.0:
            return self._make_report(False, "invalid_actual_distance", signed_error)

        phi = np.array([1.0, actual_distance], dtype=float)
        predicted_press = float(phi @ self._mean)
        parameter_variance = max(float(phi @ self._cov @ phi), 0.0)
        predictive_variance = parameter_variance + self._noise_var
        residual = press - predicted_press
        residual_sigma = math.sqrt(predictive_variance)
        standardized = residual / residual_sigma

        if abs(residual) > self.config.max_residual_ms:
            return self._make_report(
                False,
                "outlier_residual_absolute",
                signed_error,
                regression_residual_ms=residual,
                standardized_residual=standardized,
            )
        if abs(standardized) > self.config.outlier_sigma:
            return self._make_report(
                False,
                "outlier_residual_sigma",
                signed_error,
                regression_residual_ms=residual,
                standardized_residual=standardized,
            )

        projection = self._cov @ phi
        full_delta = projection * (residual / predictive_variance)
        full_radius = abs(residual) * math.sqrt(parameter_variance) / predictive_variance
        if full_radius > self.config.max_update_mahalanobis:
            scale = self.config.max_update_mahalanobis / full_radius
        else:
            scale = 1.0

        candidate_mean = self._mean + scale * full_delta
        candidate_cov = self._cov - scale * np.outer(projection, projection) / predictive_variance
        candidate_cov = 0.5 * (candidate_cov + candidate_cov.T)
        if not (np.all(np.isfinite(candidate_mean)) and np.all(np.isfinite(candidate_cov))):
            return self._make_report(False, "numerical_failure", signed_error)
        try:
            min_eigenvalue = float(np.linalg.eigvalsh(candidate_cov)[0])
        except np.linalg.LinAlgError:
            return self._make_report(False, "numerical_failure", signed_error)
        if min_eigenvalue <= 0.0:
            return self._make_report(False, "numerical_failure", signed_error)

        self._mean = candidate_mean
        self._cov = candidate_cov
        self._sample_count += 1
        return self._make_report(
            True,
            "accepted",
            signed_error,
            regression_residual_ms=residual,
            standardized_residual=standardized,
            update_scale=scale,
        )

    def choose_press_ms(
        self, distance_px: float, rng: random.Random | Any | None = None
    ) -> tuple[float, float]:
        """选择输出按压时长，并返回 (press_ms, 模型预测标准差)。

        探测幅度按当前模型不确定性线性缩放并受 max_exploration_ms 限制，
        不确定性低于 exploration_std_floor_ms 后不再扰动；最终仍受软上限约束。
        """
        base, predicted_std = self.predict_with_uncertainty(distance_px)
        allowance = 0.0
        if self.exploration_enabled:
            effective_std = max(0.0, predicted_std - self.config.exploration_std_floor_ms)
            allowance = min(
                self.config.max_exploration_ms,
                self.config.exploration_gain * effective_std,
            )
        if allowance <= 0.0:
            return base, predicted_std
        source = self._rng if rng is None else rng
        perturbation = float(source.uniform(-allowance, allowance))
        chosen = min(
            max(base + perturbation, _NUMERIC_MIN_PRESS_MS), self.config.max_press_ms
        )
        return chosen, predicted_std


@runtime_checkable
class PressExecutor(Protocol):
    """按压执行器接口。"""

    def press(
        self, duration_ms: float, press_point: PointInput | None = None
    ) -> ActionResult: ...


class DryRunExecutor:
    """干跑执行器：只返回未执行结果，不导入、不调用任何鼠标后端。"""

    def press(
        self, duration_ms: float, press_point: PointInput | None = None
    ) -> ActionResult:
        error = ""
        point: Point | None = None
        try:
            duration = float(duration_ms)
            if not math.isfinite(duration) or duration <= 0.0:
                error = "invalid duration_ms"
        except (TypeError, ValueError):
            error = "invalid duration_ms"
        if press_point is not None:
            try:
                x, y = _to_xy(press_point)
                point = Point(x=x, y=y)
            except (TypeError, ValueError) as exc:
                if not error:
                    error = f"invalid press_point: {exc}"
        return ActionResult(
            executed=False,
            duration_ms=0.0,
            press_point=point,
            error=error,
        )


_LEFT_BUTTON = "left"


class _PyAutoGUIBackend:
    """pyautogui 的薄适配层；仅在真实执行器未注入后端时按需创建。"""

    def __init__(self, pyautogui_module: Any) -> None:
        self._gui = pyautogui_module

    @property
    def FAILSAFE(self) -> bool:
        return bool(getattr(self._gui, "FAILSAFE", False))

    @FAILSAFE.setter
    def FAILSAFE(self, enabled: bool) -> None:
        self._gui.FAILSAFE = bool(enabled)

    def mouseDown(
        self,
        x: int | None = None,
        y: int | None = None,
        button: str = _LEFT_BUTTON,
    ) -> None:
        self._gui.mouseDown(x=x, y=y, button=button)

    def mouseUp(
        self,
        x: int | None = None,
        y: int | None = None,
        button: str = _LEFT_BUTTON,
    ) -> None:
        # 松手优先于 FAILSAFE，防止 failSafeCheck 抢先抛异常而让按键保持按下。
        previous = bool(getattr(self._gui, "FAILSAFE", False))
        self._gui.FAILSAFE = False
        try:
            self._gui.mouseUp(button=button)
        finally:
            self._gui.FAILSAFE = previous

    def position(self) -> tuple[int, int]:
        x, y = self._gui.position()
        return int(x), int(y)

    def fail_safe_triggered(self) -> bool:
        if not bool(getattr(self._gui, "FAILSAFE", False)):
            return False
        checker = getattr(self._gui, "failSafeCheck", None)
        exception_type = getattr(self._gui, "FailSafeException", Exception)
        if callable(checker):
            try:
                checker()
            except exception_type:
                return True
        x, y = self.position()
        return x == 0 and y == 0


def _load_pyautogui_backend() -> _PyAutoGUIBackend:
    try:
        import pyautogui
    except ImportError as exc:  # 干跑或注入后端时不依赖 pyautogui
        raise RuntimeError("真实按压执行器需要 pyautogui；干跑不需要") from exc
    # 禁用 PyAutoGUI 默认每次调用后的 0.1s PAUSE，避免污染按压计时（仅本进程）
    pyautogui.PAUSE = 0.0
    return _PyAutoGUIBackend(pyautogui)


class PyAutoGUIPressExecutor:
    """真实左键按压执行器：高精度计时、成对松开、独立看门狗与 FAILSAFE。"""

    def __init__(
        self,
        bounds: Rect,
        *,
        backend: Any | None = None,
        edge_margin_px: int = 2,
        min_duration_ms: float = 1.0,
        max_duration_ms: float = 1950.0,
        watchdog_grace_ms: float = 50.0,
        fail_safe: bool = True,
        preflight_check: Callable[[], str | None] | None = None,
        abort_check: Callable[[], bool] | None = None,
    ) -> None:
        if not isinstance(bounds, Rect):
            raise TypeError("bounds 必须是共享契约 Rect")
        if bounds.width <= 0 or bounds.height <= 0:
            raise ValueError("bounds 宽高必须为正")
        if not isinstance(edge_margin_px, int) or edge_margin_px < 0:
            raise ValueError("edge_margin_px 必须为非负整数")
        if bounds.width <= 2 * edge_margin_px or bounds.height <= 2 * edge_margin_px:
            raise ValueError("edge_margin_px 过大，bounds 内已无可用区域")
        for name, value in (
            ("min_duration_ms", min_duration_ms),
            ("max_duration_ms", max_duration_ms),
            ("watchdog_grace_ms", watchdog_grace_ms),
        ):
            number = float(value)
            if not math.isfinite(number) or number < 0.0:
                raise ValueError(f"{name} 必须为有限非负数")
        if float(min_duration_ms) <= 0.0 or float(min_duration_ms) > float(max_duration_ms):
            raise ValueError("时长范围必须满足 0 < min_duration_ms <= max_duration_ms")

        self._bounds = bounds
        self._edge_margin_px = edge_margin_px
        self._min_duration_ms = float(min_duration_ms)
        self._max_duration_ms = float(max_duration_ms)
        self._watchdog_grace_ms = float(watchdog_grace_ms)
        self._fail_safe = bool(fail_safe)
        if preflight_check is not None and not callable(preflight_check):
            raise TypeError("preflight_check 必须可调用或为 None")
        if abort_check is not None and not callable(abort_check):
            raise TypeError("abort_check 必须可调用或为 None")
        self._preflight_check = preflight_check
        self._abort_check = abort_check
        self._backend = _load_pyautogui_backend() if backend is None else backend
        for method in ("mouseDown", "mouseUp", "position"):
            if not callable(getattr(self._backend, method, None)):
                raise TypeError(f"mouse backend 缺少 {method} 方法")
        self._backend.FAILSAFE = self._fail_safe

    def _validate_press(
        self, duration_ms: float, press_point: PointInput | None
    ) -> tuple[float | None, Point | None, str]:
        try:
            duration = float(duration_ms)
        except (TypeError, ValueError):
            return None, None, "invalid duration_ms"
        if not math.isfinite(duration):
            return None, None, "invalid duration_ms"
        if not (self._min_duration_ms <= duration <= self._max_duration_ms):
            return duration, None, "duration_ms_out_of_range"
        if press_point is None:
            return duration, None, "missing press_point"
        try:
            x, y = _to_xy(press_point)
        except (TypeError, ValueError) as exc:
            return duration, None, f"invalid press_point: {exc}"
        point = Point(x=float(round(x)), y=float(round(y)))
        if not self._bounds.contains(point, margin=self._edge_margin_px):
            return duration, point, "press_point_out_of_bounds"
        return duration, point, ""

    def _fail_safe_triggered(self) -> bool:
        if not self._fail_safe:
            return False
        checker = getattr(self._backend, "fail_safe_triggered", None)
        if callable(checker):
            return bool(checker())
        x, y = self._backend.position()
        return int(x) <= 0 and int(y) <= 0

    def press(
        self, duration_ms: float, press_point: PointInput | None = None
    ) -> ActionResult:
        duration, point, error = self._validate_press(duration_ms, press_point)
        if error or duration is None or point is None:
            return ActionResult(
                executed=False,
                duration_ms=0.0,
                press_point=point,
                error=error or "invalid_press_request",
            )

        try:
            if self._fail_safe_triggered():
                return ActionResult(
                    executed=False,
                    duration_ms=0.0,
                    press_point=point,
                    error="fail_safe_triggered",
                )
        except Exception as exc:
            return ActionResult(
                executed=False,
                duration_ms=0.0,
                press_point=point,
                error=f"fail_safe_check_failed: {exc}",
            )

        if self._abort_check is not None:
            try:
                if self._abort_check():
                    return ActionResult(
                        executed=False, duration_ms=0.0, press_point=point,
                        error="abort_requested",
                    )
            except Exception as exc:
                return ActionResult(
                    executed=False, duration_ms=0.0, press_point=point,
                    error=f"abort_check_failed: {exc}",
                )
        if self._preflight_check is not None:
            try:
                preflight_error = self._preflight_check()
            except Exception as exc:
                preflight_error = f"preflight_check_failed: {exc}"
            if preflight_error:
                return ActionResult(
                    executed=False, duration_ms=0.0, press_point=point,
                    error=str(preflight_error),
                )

        release_lock = threading.Lock()
        done_event = threading.Event()
        watchdog_ready = threading.Event()
        state: dict[str, Any] = {
            "down_ok": False,
            "up_sent": False,
            "watchdog_fired": False,
            "release_error": None,
            "released_at": 0.0,
            "watchdog_deadline": 0.0,
        }

        def release_once(source: str) -> None:
            with release_lock:
                if state["up_sent"]:
                    return
                state["up_sent"] = True
                if source == "watchdog":
                    state["watchdog_fired"] = True
                # 松开失败最多重试 3 次；只有成功才清空错误并记录释放时刻。
                last_exc: BaseException | None = None
                for attempt in range(3):
                    try:
                        self._backend.mouseUp(button=_LEFT_BUTTON)
                        state["release_error"] = None
                        state["released_at"] = time.perf_counter()
                        break
                    except BaseException as exc:  # 仍要唤醒主流程与看门狗
                        last_exc = exc
                        state["release_error"] = exc
                        if attempt < 2:
                            time.sleep(0.005)
                if state["release_error"] is not None:
                    state["release_error"] = last_exc
                    state["released_at"] = time.perf_counter()
                done_event.set()

        def watchdog() -> None:
            watchdog_ready.wait()
            wait_s = float(state["watchdog_deadline"]) - time.perf_counter()
            if wait_s > 0.0:
                done_event.wait(wait_s)
            if not done_event.is_set():
                release_once("watchdog")

        watchdog_thread = threading.Thread(
            target=watchdog, name="JumpPressWatchdog", daemon=True
        )
        watchdog_thread.start()

        started_at = time.perf_counter()
        hold_deadline = started_at + duration / 1000.0
        state["watchdog_deadline"] = hold_deadline + self._watchdog_grace_ms / 1000.0
        watchdog_ready.set()

        down_error: BaseException | None = None
        abort_reason = ""
        try:
            try:
                self._backend.mouseDown(
                    x=int(point.x), y=int(point.y), button=_LEFT_BUTTON
                )
                state["down_ok"] = True
            except BaseException as exc:
                down_error = exc

            if down_error is None:
                while not done_event.is_set():
                    if self._abort_check is not None:
                        try:
                            if self._abort_check():
                                abort_reason = "abort_requested"
                                break
                        except Exception as exc:
                            abort_reason = f"abort_check_failed: {exc}"
                            break
                    try:
                        if self._fail_safe_triggered():
                            abort_reason = "fail_safe_triggered"
                            break
                    except Exception as exc:
                        abort_reason = f"fail_safe_check_failed: {exc}"
                        break
                    remaining_s = hold_deadline - time.perf_counter()
                    if remaining_s <= 0.0:
                        break
                    if remaining_s > 0.002:
                        time.sleep(min(remaining_s - 0.001, 0.005))
                    # 最后约 1ms 自旋，避免 Windows sleep 粒度影响按压时长。
        finally:
            release_once("main")
            done_event.set()
            watchdog_thread.join(timeout=0.25)

        if down_error is not None and not isinstance(down_error, Exception):
            raise down_error

        ended_at = float(state["released_at"] or time.perf_counter())
        executed = bool(state["down_ok"])
        actual_duration_ms = (
            max(0.0, (ended_at - started_at) * 1000.0) if executed else 0.0
        )
        if down_error is not None:
            message = f"mouseDown failed: {down_error}"
        elif state["watchdog_fired"]:
            message = "watchdog timeout: forced mouseUp"
        elif abort_reason:
            message = abort_reason
        elif state["release_error"] is not None:
            message = f"mouseUp failed: {state['release_error']}"
        else:
            message = ""
        if state["release_error"] is not None and "mouseUp failed" not in message:
            message += f"; mouseUp failed: {state['release_error']}"

        return ActionResult(
            executed=executed,
            duration_ms=actual_duration_ms,
            press_point=point,
            started_at=started_at,
            ended_at=ended_at,
            error=message,
        )
