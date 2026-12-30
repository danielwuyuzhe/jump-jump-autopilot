"""实跳失败自动收录：把失败现场整理成可回归的案例，全部只写本地。"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

ROOT = Path(os.environ.get("JUMP_APP_HOME") or Path(__file__).resolve().parents[2]).resolve()
FAILURES = ROOT / "90_数据与产物" / "failures"

_CAUSE_HINTS = {
    7: "executor_not_completed",
    8: "executor_exception",
    10: "wait_or_window_failure",
    11: "guard_rejected",
    12: "terminal_phase_after_landing",
    13: "landing_not_confirmed",
    15: "score_ocr_abnormal",
    16: "center_streak_limit",
}


def _relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path)


def collect_failure(run_dir: Path, exit_code: int, reason: str,
                    plan_context: dict[str, Any] | None = None,
                    last_jump: dict[str, Any] | None = None,
                    final_score: int | None = None,
                    completed_jumps: int = 0) -> Path:
    """把一次非正常结束的实跳会话归档为失败案例，返回案例 JSON 路径。"""
    FAILURES.mkdir(parents=True, exist_ok=True)
    run_dir = Path(run_dir)
    run_id = run_dir.name
    case_path = FAILURES / f"{run_id}.json"
    frames = sorted(_relative(p) for p in run_dir.glob("jump_*_raw.png"))
    pre_frame = None
    post_frame = None
    if completed_jumps > 0:
        pre_name = "jump_00_pre_raw.png" if completed_jumps == 1 else f"jump_{completed_jumps - 1:02d}_post_raw.png"
        post_name = f"jump_{completed_jumps:02d}_post_raw.png"
        pre_frame = _relative(run_dir / pre_name) if (run_dir / pre_name).exists() else None
        post_frame = _relative(run_dir / post_name) if (run_dir / post_name).exists() else None
    summary_path = run_dir / "summary.json"
    case = {
        "schema": 1,
        "run_id": run_id,
        "collected_at": time.time(),
        "status": "open",
        "exit_code": int(exit_code),
        "stop_reason": reason,
        "cause_hint": _CAUSE_HINTS.get(int(exit_code), "nonzero_exit"),
        "completed_jumps": int(completed_jumps),
        "final_score": final_score,
        "run_dir": _relative(run_dir),
        "frames": frames,
        "pre_frame": pre_frame,
        "post_frame": post_frame,
        "summary": _relative(summary_path) if summary_path.exists() else None,
        "plan_before_failure": plan_context,
        "last_jump_record": last_jump,
    }
    case_path.write_text(json.dumps(case, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    index_entry = {k: case[k] for k in ("run_id", "collected_at", "exit_code", "stop_reason", "cause_hint",
                                        "completed_jumps", "final_score", "pre_frame", "post_frame")}
    index_entry["case"] = _relative(case_path)
    with (FAILURES / "index.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(index_entry, ensure_ascii=False) + "\n")
    return case_path
