"""Phase 1 & Phase 2 Exit Test: 20-Target Click Accuracy + Optional 5 Drag-and-Drop Trials."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import statistics
import time
import tkinter as tk
from uuid import uuid4


@dataclass(slots=True)
class TargetTrialResult:
    index: int
    target_x: int
    target_y: int
    radius: int
    time_to_hit_ms: float
    miss_clicks: int


@dataclass(slots=True)
class DragTrialResult:
    index: int
    start_x: int
    start_y: int
    drop_x: int
    drop_y: int
    time_to_drop_ms: float
    failed_drops: int


def run_20_target_test(
    total_targets: int = 20,
    target_radius: int = 16,  # 32x32 px default diameter matching Phase 1 & Phase 2 PRD
    drag_trials: int = 0,
    seed: int = 42,
    output_path: Path | None = Path("logs"),
) -> dict[str, object]:
    """Launch target click + optional drag-and-drop accuracy test window."""
    if total_targets < 1 or target_radius < 1 or drag_trials < 0:
        raise ValueError("Choose at least one target, a positive radius and a nonnegative drag count.")
    rng = random.Random(seed)
    root = tk.Tk()
    root.title("Hands-Free Target & Drag Accuracy Test")
    root.state("zoomed")
    root.configure(bg="#0F172A")

    root.update_idletasks()
    width = max(800, root.winfo_width())
    height = max(600, root.winfo_height())

    canvas = tk.Canvas(root, bg="#0F172A", highlightthickness=0)
    canvas.pack(fill="both", expand=True)

    status_var = tk.StringVar(
        value=f"Click Target 1/{total_targets} — Aim and click (or press Space/Enter). ESC to abort."
    )
    lbl = tk.Label(
        root,
        textvariable=status_var,
        font=("Segoe UI", 12, "bold"),
        fg="#F8FAFC",
        bg="#1E293B",
        pady=8,
    )
    lbl.place(x=0, y=0, relwidth=1.0)

    margin = 120
    targets = [
        (rng.randint(margin, width - margin), rng.randint(margin, height - margin))
        for _ in range(total_targets)
    ]
    drags = [
        (
            rng.randint(margin, width // 2 - 40),
            rng.randint(margin, height - margin),
            rng.randint(width // 2 + 40, width - margin),
            rng.randint(margin, height - margin),
        )
        for _ in range(drag_trials)
    ]

    click_results: list[TargetTrialResult] = []
    drag_results: list[DragTrialResult] = []
    state: dict[str, object] = {
        "phase": "click",
        "idx": 0,
        "misses": 0,
        "start_ts": time.perf_counter(),
        "items": [],
        "dragging": False,
        "drag_pos": (0, 0),
    }

    def clear_items() -> None:
        for item_id in state["items"]:  # type: ignore[union-attr]
            canvas.delete(item_id)
        state["items"] = []

    def draw_current() -> None:
        clear_items()
        if state["phase"] == "click":
            idx = int(state["idx"])  # type: ignore[arg-type]
            if idx >= total_targets:
                if drag_trials > 0:
                    state["phase"] = "drag"
                    state["idx"] = 0
                    draw_current()
                    return
                root.quit()
                return
            tx, ty = targets[idx]
            r = target_radius
            c1 = canvas.create_oval(tx - r, ty - r, tx + r, ty + r, fill="#10B981", outline="#ECFDF5", width=2)
            c2 = canvas.create_oval(tx - 3, ty - 3, tx + 3, ty + 3, fill="#064E3B", outline="")
            state["items"] = [c1, c2]
            state["misses"] = 0
            state["start_ts"] = time.perf_counter()
            status_var.set(
                f"Click Target {idx + 1}/{total_targets} ({r * 2}x{r * 2} px) — Click or press Space/Enter."
            )
            return

        # Drag trial phase
        idx = int(state["idx"])  # type: ignore[arg-type]
        if idx >= len(drags):
            root.quit()
            return
        sx, sy, dx, dy = drags[idx]
        state["drag_pos"] = (sx, sy)
        state["dragging"] = False
        state["misses"] = 0
        state["start_ts"] = time.perf_counter()
        drop_r = max(32, target_radius * 2)
        src_r = max(20, target_radius)
        zone = canvas.create_rectangle(
            dx - drop_r, dy - drop_r, dx + drop_r, dy + drop_r,
            outline="#38BDF8", fill="#0C4A6E", width=3, dash=(6, 4),
        )
        token = canvas.create_oval(
            sx - src_r, sy - src_r, sx + src_r, sy + src_r,
            fill="#F59E0B", outline="#FEF3C7", width=3,
        )
        state["items"] = [zone, token]
        status_var.set(
            f"Drag Trial {idx + 1}/{len(drags)} — Drag the amber circle into the blue drop box."
        )

    def evaluate_hit(px: int, py: int) -> None:
        if state["phase"] != "click":
            return
        idx = int(state["idx"])  # type: ignore[arg-type]
        if idx >= total_targets:
            return
        tx, ty = targets[idx]
        if (px - tx) ** 2 + (py - ty) ** 2 <= target_radius ** 2:
            elapsed_ms = (time.perf_counter() - float(state["start_ts"])) * 1000.0  # type: ignore[arg-type]
            click_results.append(
                TargetTrialResult(
                    index=idx + 1,
                    target_x=tx,
                    target_y=ty,
                    radius=target_radius,
                    time_to_hit_ms=round(elapsed_ms, 1),
                    miss_clicks=int(state["misses"]),  # type: ignore[arg-type]
                )
            )
            state["idx"] = idx + 1
            draw_current()
        else:
            state["misses"] = int(state["misses"]) + 1  # type: ignore[arg-type]
            status_var.set(f"Click Target {idx + 1}/{total_targets} — Missed ({state['misses']} misses).")

    def on_press(event: tk.Event) -> None:
        if state["phase"] == "click":
            evaluate_hit(int(event.x), int(event.y))
            return
        idx = int(state["idx"])  # type: ignore[arg-type]
        sx, sy = state["drag_pos"]  # type: ignore[misc]
        src_r = max(20, target_radius)
        if (int(event.x) - sx) ** 2 + (int(event.y) - sy) ** 2 <= (src_r + 8) ** 2:
            state["dragging"] = True

    def on_motion(event: tk.Event) -> None:
        if state["phase"] != "drag" or not state["dragging"]:
            return
        items = state["items"]  # type: ignore[assignment]
        token = items[1]
        src_r = max(20, target_radius)
        px, py = int(event.x), int(event.y)
        state["drag_pos"] = (px, py)
        canvas.coords(token, px - src_r, py - src_r, px + src_r, py + src_r)

    def on_release(event: tk.Event) -> None:
        if state["phase"] != "drag" or not state["dragging"]:
            return
        state["dragging"] = False
        idx = int(state["idx"])  # type: ignore[arg-type]
        sx, sy, dx, dy = drags[idx]
        drop_r = max(32, target_radius * 2)
        px, py = int(event.x), int(event.y)
        if abs(px - dx) <= drop_r and abs(py - dy) <= drop_r:
            elapsed_ms = (time.perf_counter() - float(state["start_ts"])) * 1000.0  # type: ignore[arg-type]
            drag_results.append(
                DragTrialResult(
                    index=idx + 1,
                    start_x=sx,
                    start_y=sy,
                    drop_x=dx,
                    drop_y=dy,
                    time_to_drop_ms=round(elapsed_ms, 1),
                    failed_drops=int(state["misses"]),  # type: ignore[arg-type]
                )
            )
            state["idx"] = idx + 1
            draw_current()
        else:
            state["misses"] = int(state["misses"]) + 1  # type: ignore[arg-type]
            # Snap amber token back to origin
            state["drag_pos"] = (sx, sy)
            src_r = max(20, target_radius)
            token = state["items"][1]  # type: ignore[index]
            canvas.coords(token, sx - src_r, sy - src_r, sx + src_r, sy + src_r)

    def on_key_hit(event: tk.Event) -> None:
        del event
        px = root.winfo_pointerx() - canvas.winfo_rootx()
        py = root.winfo_pointery() - canvas.winfo_rooty()
        evaluate_hit(int(px), int(py))

    canvas.bind("<Button-1>", on_press)
    canvas.bind("<B1-Motion>", on_motion)
    canvas.bind("<ButtonRelease-1>", on_release)
    root.bind("<space>", on_key_hit)
    root.bind("<Return>", on_key_hit)
    root.bind("<Escape>", lambda e: root.quit())

    root.protocol("WM_DELETE_WINDOW", root.quit)
    session_start = time.perf_counter()
    root.after(120, draw_current)
    root.mainloop()
    ended = time.perf_counter()
    try:
        root.destroy()
    except Exception:
        pass

    times = [r.time_to_hit_ms for r in click_results]
    completed = len(click_results) == total_targets and len(drag_results) == drag_trials
    unfinished = None if completed else {
        "phase": state["phase"],
        "index": int(state["idx"]) + 1,
        "misses": int(state["misses"]),
        "elapsed_ms": round((ended - float(state["start_ts"])) * 1000, 1),
    }
    total_misses = sum(r.miss_clicks for r in click_results)
    failed_drops = sum(r.failed_drops for r in drag_results)
    if unfinished and state["phase"] == "click":
        total_misses += int(state["misses"])
    elif unfinished:
        failed_drops += int(state["misses"])
    total_attempts = len(click_results) + total_misses
    drag_times = [r.time_to_drop_ms for r in drag_results]
    summary: dict[str, object] = {
        "status": "completed" if completed else "aborted",
        "seed": seed,
        "elapsed_ms": round((ended - session_start) * 1000, 1),
        "unfinished_trial": unfinished,
        "failed_drops": failed_drops,
        "completed_targets": len(click_results),
        "requested_targets": total_targets,
        "total_misses": total_misses,
        "hit_rate_pct": round((len(click_results) / total_attempts) * 100.0, 1) if total_attempts else 0.0,
        "miss_rate_pct": round((total_misses / total_attempts) * 100.0, 1) if total_attempts else 0.0,
        "avg_time_to_target_ms": round(statistics.mean(times), 1) if times else 0.0,
        "median_time_to_target_ms": round(statistics.median(times), 1) if times else 0.0,
        "completed_drags": len(drag_results),
        "requested_drags": drag_trials,
        "avg_time_to_drop_ms": round(statistics.mean(drag_times), 1) if drag_times else 0.0,
        "trials": [asdict(r) for r in click_results],
        "drag_trials": [asdict(r) for r in drag_results],
    }
    if output_path is not None:
        if output_path == Path("logs") or output_path.is_dir():
            output_path = output_path / f"target_test_{uuid4().hex}.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        summary["output_path"] = str(output_path)
        with output_path.open("x", encoding="utf-8") as report:
            json.dump(summary, report, indent=2)
    return summary
