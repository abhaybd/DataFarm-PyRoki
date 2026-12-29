"""Polymetis-style hybrid feedback for the simulated Panda."""

import mujoco as mj
import numpy as np

# DROID config/panda/franka_hardware.yaml, not the generic Polymetis preset.
KQ = np.array([40, 30, 50, 25, 35, 25, 10])
DQ = np.array([4, 6, 5, 5, 3, 2, 1])
KX = np.array([400, 400, 400, 15, 15, 15])
DX = np.array([37, 37, 37, 2, 2, 2])


class Hybrid:
    """Use the commanded joint positions as the reference, with zero desired velocity."""

    def __init__(self, model):
        self.site = model.site("attachment_site").id
        self.jac = np.empty((6, model.nv))
        model.opt.timestep = 0.001
        # Apply torques directly, preserving Menagerie effort limits and the
        # existing gripper actuator. Keep the 50 Hz command log in position units.
        model.actuator_gainprm[:7, 0] = 1
        model.actuator_biasprm[:7] = 0
        model.actuator_ctrlrange[:7] = model.actuator_forcerange[:7]
        model.dof_damping[:7] = 0.1

    def __call__(self, model, data, action):
        mj.mj_step1(model, data)
        mj.mj_jacSite(model, data, self.jac[:3], self.jac[3:], self.site)
        j = self.jac[:, :7]
        error = action[:7] - data.qpos[:7]
        vel = data.qvel[:7]
        pd = KQ * error - DQ * vel + j.T @ (KX * (j @ error) - DX * (j @ vel))
        # MuJoCo already supplies gravity compensation on the arm.
        data.ctrl[:7] = pd + data.qfrc_bias[:7] - data.qfrc_gravcomp[:7]
        mj.mj_step2(model, data)
