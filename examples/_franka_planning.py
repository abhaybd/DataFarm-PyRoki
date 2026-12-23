"""Apply the original PyRoki example planners to a common task sequence."""

from types import SimpleNamespace

import mujoco
import numpy as np
from _franka_rollout import RejectedRollout
from _ocbench import Pose
from _pick_place_planning import SOURCE_DT, Planner, RejectedMotion
from _pick_place_scene import HOME, make_urdf
from _pick_place_timing import make_timeline

from datafarm_pyroki import (
    GripperEvent,
    MotionLeg,
    NoFeasibleIKSolutions,
    RetimingError,
    TrajectoryValidationError,
)
from datafarm_pyroki.integration import InfeasibleTrajectoryError


class TaskPlanner(Planner):
    def __init__(self, model, data, directory, learned):
        path = directory / "robot.urdf"
        make_urdf(model, data, path)
        super().__init__(model, path, datafarm=learned)

    def plan(self, task, model, data, *, tiptop=False, shared=None):
        # Only a single task/seed pair shares this geometric solution.
        if shared is None:
            shared = {}
        if "rejection" in shared:
            raise RejectedRollout(shared["rejection"])
        try:
            if "steps" not in shared:
                shared["steps"] = self._plan(task, model, data)
            return self._commands(shared["steps"], tiptop)
        except (
            RejectedMotion,
            NoFeasibleIKSolutions,
            InfeasibleTrajectoryError,
            RetimingError,
            TrajectoryValidationError,
        ) as exc:
            if "steps" not in shared:
                shared["rejection"] = str(exc)
            raise RejectedRollout(str(exc)) from exc

    def _plan(self, task, model, data):
        # The robot is identical for every seed. Reuse the compiled solvers.
        self.model = model
        self.scratch = mujoco.MjData(model)
        self.scratch.qpos[:] = data.qpos
        self.leg_records.clear()
        self.ik_records.clear()
        steps = []
        q = HOME.copy()

        def move(name, target, track=True):
            nonlocal q
            quat = target.rotation.as_quat()[[3, 0, 1, 2]]
            end = self.endpoint(
                target.xyz, q, wxyz=quat, joint_margin=0.04 if "drawer" in task.name else 0.0
            )
            path = self.leg(q, end, name, track_pose=track)
            steps.append(MotionLeg(path, SOURCE_DT, name))
            q = end

        def raised(p):
            if task.articulated:
                return Pose(p.xyz - 0.11 * p.rotation.as_matrix()[:, 2], p.rotation)
            return Pose(np.r_[p.xyz[:2], max(0.22, p.xyz[2] + 0.11)], p.rotation)

        start = task.handle(0) if task.articulated else task.source(data)
        goal = task.handle(1) if task.articulated else task.target
        move("approach", raised(start), False)
        move("grasp", start)
        steps.append(GripperEvent("close", gripper="robotiq", dwell_seconds=0.7))
        if task.articulated:
            for i, u in enumerate(np.linspace(0, 1, 5 if task.hinge else 2)[1:]):
                move(f"move_{i}", task.handle(u))
        else:
            move("lift", raised(start))
            if task.insert is None:
                move("transfer", raised(goal), False)
            else:
                move("align", Pose(task.insert, goal.rotation))
            move("place", goal)
        steps.append(GripperEvent("open", gripper="robotiq", dwell_seconds=0.55))
        move("retreat", raised(goal))
        steps.append(MotionLeg(self.leg(q, HOME, "home"), SOURCE_DT, "home"))
        return steps

    def _commands(self, steps, tiptop):
        if tiptop:
            from _franka_tiptop import timeline

            path, times, events, records, _ = timeline(steps)
        else:
            args = SimpleNamespace(retime=True, retime_starts=3, retime_iterations=50)
            path, times, events, records, _ = make_timeline(self, steps, args)
        grid = np.arange(0, times[-1] + 0.02, 0.02)
        arm = np.stack([np.interp(grid, times, col) for col in path.T], axis=1)
        grip = (grid >= events[0]["time"]) & (grid < events[1]["time"])
        return np.column_stack([arm, 255.0 * grip]), records
