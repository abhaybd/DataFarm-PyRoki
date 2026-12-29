"""Score saved and live FAST rollouts with the same pre-decode observations."""

import numpy as np
from study import HZ

EXHAUSTED = "FAST retries exhausted"
PLACEMENTS = {"block", "bowl", "tabletop", "beside_bowl", "beside_tabletop"}


def exhausted(row):
    # The strict failure reason may be a motion violation or empty after success.
    return row.get("decode_exhausted", row["reason"] == EXHAUSTED)


def query_ticks(count, dt, chunk):
    """50 Hz state indices immediately before each call, including the failed call."""
    interval = chunk / (dt * HZ)
    ticks = np.rint(np.arange(1, int(count / interval) + 1) * interval).astype(int)
    return np.unique(np.append(ticks[ticks < count], count))


def score(row, task, q=None, ctrl=None, dt=0.02, *, goal_at=None, chunk=8):
    """Keep ordinary final-state scoring. A failed query cannot undo prior success.

    goal_at is a lazy physical-goal check at a recorded state. The controller
    has executed exactly i commands when the policy sees q[i].
    """
    from _franka_rollout import motion_failure

    failed = exhausted(row)
    reached = row["reached"]
    placement = task in PLACEMENTS
    fields = {}
    if placement:
        if q.shape != (len(ctrl) + 1, 22) or not np.isclose(dt, 0.02):
            raise ValueError("Expected a 50 Hz pick-and-place trace")
        closed = ctrl[:, 7] > 127
        raised = (q[1:, 17] - q[0, 17] > 0.05) & closed
        starts = (
            np.flatnonzero(np.convolve(raised.astype(int), np.ones(5), mode="valid") == 5)
            if len(raised) >= 5
            else []
        )
        first_lift = int(starts[0]) + 5 if len(starts) else None

        def released(i):
            return (
                first_lift is not None
                and i > first_lift
                and not closed[i - 1]
                and max(q[i, 7], q[i, 11]) < 0.1
            )

        if task in ("tabletop", "beside_tabletop"):
            # Historical runs used the shorter brick's height cutoff.
            reached = goal_at(q[-1])
        completed = bool(reached and released(len(ctrl)))
        fields.update(close=bool(closed.any()), lift=first_lift is not None)
    else:
        completed = reached

    if failed and not completed and goal_at is not None:
        for i in query_ticks(len(q) - 1, dt, chunk)[:-1]:
            if placement and not released(i):
                continue
            if goal_at(q[i]):
                reached = completed = True
                break

    reason = row["reason"]
    if failed:
        reason = motion_failure(row) if completed else EXHAUSTED
    elif reason in (None, "task goal"):
        reason = None if reached else "task goal"
    if placement:
        fields["pick_place"] = bool(
            completed and reason in (None, "joint tracking", "joint limits", "collision")
        )
    return dict(
        **fields,
        reached=bool(reached),
        reason=reason,
        success=reason is None,
        decode_exhausted=failed,
        decode_after_success=bool(failed and completed),
    )


def score_trace(path, row, task, *, episode=None, chunk=8):
    """Reconstruct physics only when a stored outcome cannot answer the question."""
    if task not in PLACEMENTS and not (
        exhausted(row) and task in ("open_microwave", "open_drawer", "front_drawer", "mug")
    ):
        return score(row, task)
    from _franka_rollout import DT

    def goal_at(pose):
        nonlocal episode
        import mujoco as mj

        if episode is None:
            from pathlib import Path

            from _pick_place_scene import fetch_assets
            from retention import Probe

            episode = Probe(task, row["seed"], fetch_assets(Path("work/assets")))
        data = mj.MjData(episode.model)
        data.qpos[:] = pose
        mj.mj_fwdPosition(episode.model, data)
        return bool(episode.task.outcome(episode.model, data)[0])

    if episode is not None:
        q = np.asarray(episode.states)
        ctrl = np.asarray(episode.actions).reshape(-1, 8)
        dt = DT
    else:
        with np.load(path) as trace:
            q, ctrl, dt = trace["qpos"], trace["ctrl"].reshape(-1, 8), float(trace["dt"])
    return score(row, task, q, ctrl, dt, goal_at=goal_at, chunk=chunk)
