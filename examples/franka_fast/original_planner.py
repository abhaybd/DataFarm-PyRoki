"""Use DATAFARM's own TiPToP / cuRobo stack on known MuJoCo scenes."""

from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import torch
import yaml
from _franka_rollout import DT, RejectedRollout, tool
from curobo.geom.types import Cuboid, WorldConfig
from curobo.rollout.cost.pose_cost import PoseCostMetric
from curobo.types.math import Pose
from curobo.types.state import JointState
from curobo.wrap.reacher.motion_gen import MotionGenPlanConfig
from cutamp.envs import TAMPEnvironment
from cutamp.motion_solver import _plan_transit
from cutamp.particle_initialization import select_posture_branch
from cutamp.robots import load_panda_robotiq_container
from cutamp.tamp_domain import HandEmpty, On
from droid_sim import RESET
from tiptop import motion_planning as mp
from tiptop.config import as_robot_type
from tiptop.planning import build_tamp_config, run_planning
from tiptop.trajectory_blending import arm_joint_limits, blend_cutamp_plan, resolve_blend_config


def matrix(pose):
    result = np.eye(4)
    result[:3, :3] = pose.rotation.as_matrix()
    result[:3, 3] = pose.xyz
    return result


def commands(plan):
    """Honor TiPToP's returned time grid, with identical gripper holds to the JAX port."""
    times, positions, events = [], [], []
    now = 0.0
    for step in plan:
        if step["type"] == "trajectory":
            q = step["plan"].position.detach().cpu().numpy()
            if positions and not np.allclose(q[0], positions[-1][-1], atol=0.003):
                raise ValueError("Discontinuous stroke")
            start = int(bool(positions))
            positions.append(q[start:])
            times.append(now + np.arange(start, len(q)) * step["dt"])
            now = times[-1][-1]
        else:
            events.append(now)
            now += step["dwell"]
            positions.append(positions[-1][-1:])
            times.append([now])
    close, release = events
    t = np.concatenate(times)
    grid = np.arange(0, now + DT, DT)
    arm = np.stack([np.interp(grid, t, col) for col in np.concatenate(positions).T], axis=1)
    grip = (grid >= close) & (grid < release)
    return np.column_stack([arm, 255.0 * grip])


class OriginalPlanner:
    def __init__(self, root=Path("work/original/DATAFARM"), *, mode="original"):
        self.mode = mode
        cfg = yaml.safe_load(
            (root / "data_collection/configs/place_toys_on_plate.yaml").read_text()
        )
        ov = cfg["tamp_overrides"]
        ov["encoder_path"] = str((root / ov["encoder_path"]).resolve(strict=True))
        self.overrides = ov
        self.blend = resolve_blend_config(ov)
        self.apex = mp.resolve_transit_apex(ov)
        self.config = build_tamp_config(
            ov["num_particles"],
            60,
            ov["opt_steps_per_skeleton"],
            "panda_robotiq",
            mp.resolve_time_dilation_factor(ov, 0.2),
            traj_length_norm=mp.resolve_traj_length_norm(ov),
            grasp_center_cost=mp.resolve_grasp_center_cost(ov),
            posture_selection=mp.resolve_posture_selection(ov),
            transit_apex_height=self.apex[0],
            transit_apex_min_dist=self.apex[1],
        )
        table = Cuboid(name="table", dims=[1.8, 1.30, 0.07], pose=[0.35, 0, -0.035, 1, 0, 0, 0])
        world = WorldConfig(cuboid=[table])
        with as_robot_type("panda_robotiq"):
            self.gen = mp.get_motion_gen(
                world,
                0.0,
                num_spheres=self.config.coll_n_spheres,
                warmup_iters=0,
                use_cuda_graph=False,
                cost_overrides=ov,
            )
            self.ik = mp.get_ik_solver(
                world, 1, warmup_iters=0, num_seeds=mp.resolve_ik_num_seeds(ov)
            )
        self.table = table
        self.tensor = self.gen.tensor_args.to_device
        self.kin = self.gen.kinematics
        self.limits = arm_joint_limits(self.gen, 7)
        self.weights = [
            r.vae_manifold_cost
            for r in self.gen.get_all_rollout_instances()
            if hasattr(r, "vae_manifold_cost") and r.vae_manifold_cost.enabled
        ]
        print(
            "Limits", self.limits, "encoder costs", [float(w.weight.item()) for w in self.weights]
        )
        if not self.weights or any(float(w.weight.item()) != 25000 for w in self.weights):
            raise ValueError("Original DATAFARM gradient cost required")

    def calibrate(self, model):
        """Resolve the rigid transform between grasp_frame and the simulated pinch site."""
        data = mujoco.MjData(model)
        transforms = []
        for q in (
            RESET,
            RESET + [0.2, 0.2, 0.3, 0.2, 0.1, -0.1, 0.4],
            RESET + [-0.15, -0.1, 0.1, 0.1, -0.4, 0.2, -0.2],
        ):
            data.qpos[:7] = q
            mujoco.mj_forward(model, data)
            fk = self.kin.get_state(self.tensor(q[None])).ee_pose.get_matrix()[0].cpu().numpy()
            transforms.append(np.linalg.inv(matrix(tool(data))) @ fk)
        if not np.allclose(transforms, transforms[0], atol=1e-5):
            raise ValueError(f"Inconsistent arm kinematics {transforms}")
        return transforms[0]

    def plan(self, task, model, data):
        self.gen.reset()
        self.ik.reset_seed()
        self.ik_records = []
        self.leg_records = []
        steps = []
        transform = self.calibrate(model)
        self.ik_records.append(dict(pinch_from_grasp_frame=transform.tolist()))
        if task.name == "block":
            return self.block(task, data, transform)
        if task.name != "open_microwave":
            raise ValueError(task.name)
        home = JointState.from_position(self.tensor(RESET[None]))
        last = home
        cfg = MotionGenPlanConfig(
            timeout=0.25,
            enable_finetune_trajopt=False,
            time_dilation_factor=self.config.time_dilation_factor,
        )
        constrained = cfg.clone()
        constrained.pose_cost_metric = PoseCostMetric(
            hold_partial_pose=True,
            hold_vec_weight=self.tensor([0.1, 0.1, 0.1, 0.1, 0.1, 0.0]),
            project_to_goal_frame=True,
        )

        def move(name, fraction, standoff=0):
            nonlocal last
            if name == "home":
                results = [self.gen.plan_single_js(last, home, cfg)]
            else:
                target = matrix(task.handle(fraction))
                target[:3, 3] -= standoff * target[:3, 2]
                goal = self.tensor(target @ transform)
                pose = Pose.from_matrix(goal)
                if self.mode == "original_js":
                    ik = self.ik.solve_batch(pose, return_seeds=self.config.posture_selection_seeds)
                    q = select_posture_branch(ik, pose, self.ik, self.config)
                    self.ik_records.append(dict(name=name, q=q[0].tolist()))
                    results = [self.gen.plan_single_js(last, JointState.from_position(q), cfg)]
                elif name == "approach":
                    results, final = _plan_transit(
                        self.gen, last, goal, cfg, SimpleNamespace(kin_model=self.kin), *self.apex
                    )
                    if results is None:
                        raise RejectedRollout(f"{name} {final.status}")
                else:
                    results = [
                        self.gen.plan_single(
                            last, pose, constrained if name in ("grasp", "retreat") else cfg
                        )
                    ]
            for result in results:
                if not result.success:
                    raise RejectedRollout(f"{name} {result.status}")
                path = result.get_interpolated_plan()
                last = JointState.from_position(path.position[-1:].clone())
                self.leg_records.append(
                    dict(
                        name=name,
                        duration=float((len(path.position) - 1) * result.interpolation_dt),
                        optimized_steps=int(result.optimized_plan.position.shape[-2]),
                        optimized_dt=float(result.optimized_dt),
                    )
                )
                steps.append(
                    dict(type="trajectory", plan=path, dt=result.interpolation_dt, label=name)
                )
                print("Leg", self.leg_records[-1])

        move("approach", 0, 0.11)
        move("grasp", 0)
        steps.append(dict(type="gripper", dwell=0.7))
        for i in range(4):
            move(f"move_{i}", (i + 1) / 4)
        steps.append(dict(type="gripper", dwell=0.55))
        move("retreat", 1, 0.11)
        move("home", None)
        blended = blend_cutamp_plan(steps, self.blend, *self.limits)
        return self.finish(blended)

    def block(self, task, data, transform):
        obj = data.body("object")
        cube = Cuboid(
            name="block", dims=[0.04, 0.04, 0.04], pose=[*obj.xpos.tolist(), *obj.xquat.tolist()]
        )
        disc = Cuboid(
            name="disc",
            dims=[0.105, 0.105, 0.016],
            pose=[*task.goal[:2].tolist(), 0.008, 1, 0, 0, 0],
        )
        surfaces = [self.table, disc]
        env = TAMPEnvironment(
            name="block",
            movables=[cube],
            statics=surfaces,
            type_to_objects={"Movable": [cube], "Surface": surfaces},
            goal_state=frozenset({HandEmpty.ground(), On.ground("block", "disc")}),
        )
        world_from_cube = np.eye(4)
        world_from_cube[:3, :3] = obj.xmat.reshape(3, 3)
        world_from_cube[:3, 3] = obj.xpos
        if not hasattr(self, "tool_from_ee"):
            self.tool_from_ee = load_panda_robotiq_container(self.gen.tensor_args).tool_from_ee
        cube_from_ee = np.linalg.inv(world_from_cube) @ matrix(task.source(data)) @ transform
        proposal = self.tensor(cube_from_ee) @ torch.linalg.inv(self.tool_from_ee)
        grasps = {"block": dict(grasps_obj=proposal[None], confidences_pt=self.tensor([1.0]))}
        with as_robot_type("panda_robotiq"):
            plan, elapsed, reason = run_planning(
                env,
                self.config,
                RESET.copy(),
                self.ik,
                grasps,
                self.gen,
                surfaces,
                cost_overrides=self.overrides,
            )
        if plan is None:
            raise RejectedRollout(str(reason))
        self.leg_records.append(dict(planning_seconds=elapsed))
        for s in plan:
            if s["type"] == "gripper":
                s["dwell"] = {"close": 0.7, "open": 0.55}[s["action"]]
        return self.finish(plan)

    def finish(self, blended):
        if not any(w._pack is not None for w in self.weights):
            raise RuntimeError("Encoder was never evaluated")
        records = [
            dict(
                duration=float((len(s["plan"].position) - 1) * s["dt"]),
                dt=float(s["dt"]),
                label=s["label"],
            )
            for s in blended
            if s["type"] == "trajectory"
        ]
        if len(records) != 3:
            raise RejectedRollout("TipTop retimer fell back to unretimed segments")
        print("Retimed", records)
        return commands(blended), records
