"""Execute both joint plans and feedback Cartesian plans through one physics loop."""

import mujoco
import numpy as np
from _ocbench import Pose, articulate, pick_place
from _pick_place_scene import HOME, initial_state
from scipy.spatial.transform import Rotation

DT = 0.02
MAX_SPEED = np.array([2.175] * 4 + [2.61] * 3)


def motion_failure(metrics):
    """Original demonstrator acceptance checks, also reported for policy rollouts."""
    if metrics["penetration_m"]:
        return "collision"
    if metrics["violation_rad"] > 0.002:
        return "joint limits"
    if metrics["peak_tracking_rad"] > 0.15:
        return "joint tracking"
    return None


class RejectedRollout(RuntimeError):
    """The feedback controller or physical simulation could not finish."""


def tool(data):
    site = data.site("rq_pinch")
    return Pose(site.xpos.copy(), Rotation.from_matrix(site.xmat.reshape(3, 3)))


class PinchIK:
    """Damped differential IK with a fixed home posture in the null space."""

    def __init__(self, model):
        self.model = model
        self.scratch = mujoco.MjData(model)
        self.site = model.site("rq_pinch").id
        self.jac = np.empty((6, model.nv))
        self.limits = model.jnt_range[:7].T

    def solve(self, previous, xyz, rotation):
        q = previous.copy()
        d = self.scratch
        for _ in range(4):
            d.qpos[:7] = q
            mujoco.mj_fwdPosition(self.model, d)
            current = tool(d)
            error = np.concatenate(
                [xyz - current.xyz, (rotation * current.rotation.inv()).as_rotvec()]
            )
            if np.linalg.norm(error) < 1e-5:
                break
            mujoco.mj_jacSite(self.model, d, self.jac[:3], self.jac[3:], self.site)
            j = self.jac[:, :7]
            rest = 0.002 * (HOME - q)
            delta = rest + j.T @ np.linalg.solve(j @ j.T + 0.0001 * np.eye(6), error - j @ rest)
            q = np.clip(q + delta, *self.limits)
        return previous + np.clip(q - previous, -DT * MAX_SPEED, DT * MAX_SPEED)


class Episode:
    def __init__(self, task, model, *, home=HOME):
        self.task = task
        self.substep = None
        self.model = model
        self.data = initial_state(model, home)
        if task.articulated:
            self.data.joint("travel").qpos[0] = task.joint(0)
            mujoco.mj_forward(model, self.data)
        if task.outcome(model, self.data)[0]:
            raise ValueError("Task already satisfied at reset")
        self.home = tool(self.data)
        self.states = [self.data.qpos.copy()]
        self.actions = []
        self.retries = []
        self.gate_ticks = 0
        self.max_tracking = 0.0
        self.collision = 0.0
        self.worst_pair = None
        self.max_tcp_error = 0.0
        self.limit_error = 0.0
        self.arm = model.body_rootid == model.body("link0").id
        self.names = [model.body(i).name for i in range(model.nbody)]

    def check_contacts(self):
        for c in self.data.contact:
            if c.dist >= -max(0.001, self.collision):
                continue
            a, b = self.model.geom_bodyid[c.geom]
            if not (self.arm[a] or self.arm[b]):
                continue
            names = self.names[a], self.names[b]
            if set(names) == {"world", "link0"} or all(n.startswith("rq_") for n in names):
                continue
            if ("object" in names or "second_block" in names) and any(
                n.startswith("rq_") for n in names
            ):
                if not self.task.articulated or any(
                    self.model.geom(int(g)).name.startswith(("handle", "support_")) for g in c.geom
                ):
                    continue
            self.collision = -c.dist
            self.worst_pair = names

    def step(self, action):
        d = self.data
        lo, hi = self.model.jnt_range[:7].T
        d.ctrl[:] = action
        for _ in range(round(DT / self.model.opt.timestep)):
            if self.substep is None:
                mujoco.mj_step(self.model, d)
            else:
                self.substep(self.model, d, action)
            self.check_contacts()
            self.limit_error = max(
                self.limit_error, np.max(lo - d.qpos[:7]), np.max(d.qpos[:7] - hi)
            )
        if not np.isfinite(d.qpos).all():
            raise RejectedRollout("Unstable physics")
        self.max_tracking = max(self.max_tracking, np.max(np.abs(d.qpos[:7] - action[:7])))
        self.states.append(d.qpos.copy())
        self.actions.append(action.copy())

    def ocbench(self, rng, *, omit=None):
        d, task = self.data, self.task
        ik = PinchIK(self.model)
        q = d.qpos[:7].copy()
        for retry in range(3):
            if task.articulated:
                plan = articulate(rng, tool(d), self.home, task.handle, hinge=task.hinge, omit=omit)
            else:
                z = d.body("object").xpos[2]
                order = 4 if task.name == "block" else 2
                plan = pick_place(
                    rng,
                    tool(d),
                    self.home,
                    task.source(d),
                    task.target,
                    order=order,
                    retry=retry,
                    insert=task.insert,
                )
            # Round each gate up to a control tick, issuing its exact pose.
            times = np.minimum(np.arange(0, plan.times[-1] + DT, DT), plan.times[-1])
            gates = set()
            lift = None
            for frame, t in zip(plan.frames, plan.times, strict=True):
                idx = int(np.searchsorted(times, t))
                if frame.gate:
                    times[idx] = t
                    gates.add(idx)
                if frame.name == "postpick":
                    lift = idx
            xyz, rotations, grip = plan.sample(times)
            if not task.articulated:
                # Keep the fingertip sweep above the table during tilted closure.
                xyz[:, 2] = np.maximum(
                    xyz[:, 2], 0.018 + 0.045 * np.abs(rotations.as_matrix()[:, 2, 1])
                )
            for i, (p, r, g) in enumerate(zip(xyz, rotations, grip, strict=True)):
                for tick in range(101):
                    q = ik.solve(q, p, r)
                    self.step(np.r_[q, 255 * g])
                    error = np.linalg.norm(p - d.site("rq_pinch").xpos)
                    self.max_tcp_error = max(self.max_tcp_error, error)
                    if i not in gates or error <= 0.04:
                        break
                    self.gate_ticks += 1
                else:
                    raise RejectedRollout("Tracking gate timed out")
                if i == lift and d.body("object").xpos[2] - z < 0.025 and retry < 2:
                    self.retries.append(len(self.actions))
                    break
            else:
                return

    def finish(self, path, rejection=None):
        support_ticks = 0
        if rejection is None:
            for remaining in reversed(range(round(1.2 / DT))):
                self.step(self.actions[-1])
                if self.task.name == "mug" and remaining < round(0.5 / DT):
                    # Intermittent contacts are normal while the mug swings.
                    _, metrics = self.task.outcome(self.model, self.data)
                    support_ticks += int(metrics["supported"] and metrics["threaded"])
        states = np.asarray(self.states)
        actions = np.asarray(self.actions)
        np.savez_compressed(path, qpos=states, ctrl=actions, dt=DT)
        if len(actions):
            lo, hi = self.model.jnt_range[:7].T
            self.limit_error = max(
                self.limit_error, np.max(lo - actions[:, :7]), np.max(actions[:, :7] - hi)
            )
        reached, details = self.task.outcome(
            self.model, self.data, recent_support=support_ticks >= 5
        )
        if self.task.name == "mug":
            details["support_ticks"] = support_ticks
        motion = dict(
            peak_tracking_rad=float(self.max_tracking),
            violation_rad=float(self.limit_error),
            penetration_m=float(self.collision),
        )
        if rejection is None:
            rejection = motion_failure(motion) or (None if reached else "task goal")
        return dict(
            success=rejection is None,
            reason=rejection,
            reached=bool(reached),
            seconds=round(len(actions) * DT, 2),
            retry_steps=self.retries,
            gate_ticks=self.gate_ticks,
            **motion,
            peak_ik_tracking_m=self.max_tcp_error or None,
            collision_pair=self.worst_pair,
            **details,
        )
