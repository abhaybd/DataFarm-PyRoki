# Franka demonstration benchmark

This experiment measures whether a motion generator can execute a task in MuJoCo.
The learned inputs are the frozen DROID Franka posture GMM and motion encoder
[pinned by the package](../src/datafarm_pyroki/assets.py). All three planners
receive object poses and known task geometry. No perception, imitation learning,
VLA fine-tuning or real robot execution is involved.

## Measured results

The [trial log](results/franka_trials.csv) and [summary](results/franka_summary.json)
cover 420 attempts. The initial MuJoCo joint states matched exactly across
methods for each task and seed. Each cell below contains 20 attempts.
The first table reports the fraction that met the object and motion criteria.

| Task | OCBench-style | DATAFARM | Raw TAMP |
| --- | ---: | ---: | ---: |
| Block on disc | 17/20 (85%) | 20/20 (100%) | 20/20 (100%) |
| Brick in bowl | 19/20 (95%) | 19/20 (95%) | 20/20 (100%) |
| Open drawer | 20/20 (100%) | 20/20 (100%) | 20/20 (100%) |
| Close drawer | 17/20 (85%) | 20/20 (100%) | 20/20 (100%) |
| Open microwave | 11/20 (55%) | 20/20 (100%) | 20/20 (100%) |
| Close microwave | 18/20 (90%) | 20/20 (100%) | 20/20 (100%) |
| Hang mug | 8/20 (40%) | 16/20 (80%) | 20/20 (100%) |
| **Pooled** | **110/140 (78.6%)** | **135/140 (96.4%)** | **140/140 (100%)** |

Raw TAMP saturated these simplified tasks. These runs provide no evidence
of a direct success gain over raw TAMP. DATAFARM passed 25 more trials than
OCBench-style, with the largest differences in opening the microwave and
hanging the mug. Twenty trials per cell give limited precision.

| Diagnostic | OCBench-style | DATAFARM | Raw TAMP |
| --- | ---: | ---: | ---: |
| Reached final state including mug height | 121/140 | 135/140 | 140/140 |
| Object goal only, ignoring mug height | 128/140 (91.4%) | 139/140 (99.3%) | 140/140 (100%) |
| Mug supported and threaded | 15/20 | 20/20 | 20/20 |
| Mean simulated time including settling, executed trials | 12.06 s | 20.20 s | 15.24 s |

Eleven OCBench episodes reached the required final state but exceeded the
arm tracking threshold. One other episode failed both checks. OCBench
retried four of 60 lift tasks, once each, and none passed the primary
criteria after retrying. Neither PyRoki method replanned. One DATAFARM bowl
plan exceeded the solver's constraint tolerance and failed before execution.
The other four DATAFARM failures were hanging mugs below the 70 mm cutoff.
Seven OCBench mugs were also hanging below that cutoff. The final states of
all 55 supported, threaded mugs were clear of the table.

The runs used the locked CPU environment with MuJoCo 3.17.0 and JAX
0.12.0.1. Separate processes ran the methods with task subsets. Seeds fix
scene inputs and heuristic draws. Solver trajectories can vary across runs.
A repeat of the seed 0 drawer opening chose the same IK candidates and
passed again, with a DATAFARM duration of 18.56 s versus 17.28 s originally.

## Reproduce the comparison

From the repository root, run the following commands with the locked environment.
The first two commands need access to Hugging Face and GitHub on a cold cache.

```sh
uv sync --frozen --extra planning --extra simulation
uv run --frozen --extra planning --extra simulation python examples/franka_benchmark.py run
uv run --frozen --extra planning --extra simulation python examples/franka_benchmark.py report
uv run --frozen --extra planning --extra simulation python examples/franka_benchmark.py demos
MUJOCO_GL=egl uv run --frozen --extra planning --extra simulation python examples/franka_benchmark.py video
```

Only video needs OpenGL. Omit the EGL setting for a desktop GL context.
The main run defaults to seven tasks, three methods and 20 trials per cell.
Use `--output work/my-run` for a new run and pass the same output folder to
subsequent commands. Existing results are protected from overwrite by `run`.
For a quick test, use `--tasks block open_drawer --trials 1` with run and
report. For larger experiments, separate run processes can write disjoint
task or method subsets into one folder. Warm the asset cache first.
JAX compiles the IK, trajectory and timing solvers on CPU. A persistent
`JAX_COMPILATION_CACHE_DIR` can help across processes.

- `run` writes each trial under `work/franka/<task>/<seed>/<method>/`.
  `trajectory.npz` includes simulator states (`qpos`, initial plus one per
  command), eight actuator targets (`ctrl`) and the 20 ms command interval
  (`dt`). `result.json` records the outcome, rejection, retry indices, gate
  waits and tracking diagnostics. Successful planning also produces
  `planning.json` for the two PyRoki methods.
- `report` checks scene parameters against the seed, requires every requested
  trial and writes `trials.csv`, `trials.jsonl` and `summary.json`. The pooled
  rate divides total successes by total attempts. Failed plans count as attempts.
- `demos` builds `demos.csv` from the first 20 successful trajectories per
  task and method in seed order. It reuses the evaluation runs and adds higher
  seeds where needed, up to `--max-attempts` (100 by default). This is a
  collection of state and control traces. For downstream training, reserve a
  fresh, disjoint evaluation set. Extra trials do not change the fixed report.
- `video` replays recorded states from seed 0 at 25 fps, side by side, in
  `videos/`. Use `--start 5` to render seed 5 or
  `--methods ocbench datafarm tamp` for three panels. Both cameras use the
  same clock. Shorter trials hold their last frame.

## What changes between methods

The [scenes](../examples/_franka_tasks.py) reuse the example's Menagerie
Panda arm, Robotiq 2F-85, gravity compensation and contact model. Objects,
drawers and doors move through simulated contacts without attachments or
pose corrections. Each trial starts at home. All methods issue seven joint
positions and one gripper target at 50 Hz with ten 2 ms physics steps per
command and a 1.2 s settling period.

**OCBench-style** uses the [cube](https://github.com/seohongpark/ocbench/blob/ab6a2c2602b9ac2196e786aea7b7fab2fe779d98/ocbench/oracles/primitives/cube.py),
[drawer](https://github.com/seohongpark/ocbench/blob/ab6a2c2602b9ac2196e786aea7b7fab2fe779d98/ocbench/oracles/primitives/drawer.py)
and [interpolation](https://github.com/seohongpark/ocbench/blob/ab6a2c2602b9ac2196e786aea7b7fab2fe779d98/ocbench/oracles/primitives/primitive.py)
rules under the [OCBench MIT license](../licenses/OCBench.txt).
The [port](../examples/_ocbench.py) samples one Cartesian plan per attempt.
It uses centered cubic Hermite position interpolation, curved approaches,
quintic easing for orientation and grip, and segment duration floors based
on 0.3 m/s. The drawer uses its own upstream jitter and approach offsets.

The [controller](../examples/_franka_rollout.py) warm-starts damped IK from
the previous command, with the home posture as a null-space preference and
joint speed clipping. The pinch site's local +Z points down and 255 closes
the fingers. The plan waits for 4 cm tracking at pregrasp and preplace
(approach and grasp for articulated tasks), with a two-second timeout.
A lift under 2.5 cm triggers up to two replans from measured poses, shrinking
perturbations by 0.75 each time. Retries stay in the same trajectory.

Franka adaptations include returning home, limiting the fingertip sweep near
the table, and using four grasp orientations on the square block and two
jaw-equivalent orientations for the brick and mug. The mug uses up to 5° of
initial tilt and a horizontal insertion from 10.5 cm in front of the goal.
The microwave uses three intermediate poses along the hinge arc. These are
custom tabletop models and extensions of the primitives, so the rates are
specific to this setup.

**Raw TAMP** uses the example's nearest feasible IK and fixed-clock PyRoki
trajectory optimization. **DATAFARM** uses GMM ranking, a whole-leg encoder
cost of weight 0.3, and learned retiming with 16 knots, three starts and
50 optimizer iterations per segment to bound CPU cost. Both use 24 IK seeds,
20 waypoints per leg at 0.1 s, and 0.7/0.55 s close/open dwells.
Both follow the same [task sequence](../examples/_franka_planning.py).
The comparison includes differences in motion timing, approach geometry and
feedback. It does not isolate the causal effect of any individual component.

## Success criteria

Scene parameters use NumPy seeds from the task index and trial number.
Pilots used scene seed 913. The reported evaluation uses seeds 0–19.
Pick locations vary by ±4.5 cm in X and ±6 cm in Y. Block and brick yaw vary
by ±0.25 rad. Cabinet placement varies by ±2.5 cm in X and up to ±10 cm in Y.

| Task | Required final state |
| --- | --- |
| Block on disc | Center within 47 mm of disc center in XY and within 8 mm of 36 mm height |
| Brick in bowl | Center within 60 mm of bowl center in XY and between 20 and 50 mm high |
| Open or close drawer | Within 14 mm of the requested end of the 140 mm slide |
| Open or close microwave | Within 0.1 rad of the requested end of the 1 rad hinge |
| Hang mug | Peg contact, peg axis crossing the handle opening and mug center above 70 mm |

`reached` records the final state criterion. The primary `success` also
requires a completed plan, no unintended robot penetration over 1 mm, arm
position limit violations at most 0.002 rad, and peak arm tracking error at
control ticks at most 0.15 rad. Intended gripper contact with the manipulated
item or handle is allowed. The checks apply to simulation only.

The additional `object_goal` sensitivity analysis counts the final object
state alone and drops the mug center-height check while retaining peg contact
and threading. A freely swinging mug can hang below the height cutoff. This
secondary measure was added after inspecting the first mug outcomes.
