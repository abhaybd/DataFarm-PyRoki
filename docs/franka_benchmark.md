# Franka demonstration benchmark

> **Historical comparison.** The archived three-method results used the modified
> DATAFARM retimer. The separate raw TAMP timing check uses the current code.
> For exact reproduction use the [archived checkout](franka_timing.md#recovering-the-modified-retimer).
> The archived DATAFARM and raw TAMP trials used 20 waypoints per leg at 0.10 s.
> Both now plan with 32 waypoints at 0.15 s. DATAFARM uses the [JAX TiPToP port](retiming.md).
> Raw TAMP now uses [joint-limit timing](integration.md#sampling-and-validating-a-complete-plan).
> Generate fresh trials under `work/franka-tiptop` and render training data
> under `work/fast-v4` to keep the datasets separate.

This experiment measures whether a motion generator can execute a task in MuJoCo.
The learned inputs are the frozen DROID Franka posture GMM and motion encoder
[pinned by the package](../src/datafarm_pyroki/assets.py). All three planners
receive object poses and known task geometry. No perception, imitation learning,
VLA fine-tuning or real robot execution is involved.

## Current raw TAMP timing check

With 32 waypoints per leg and joint-limit time scaling, raw TAMP passed
[100/100 MuJoCo trials](results/franka_tamp_limits.csv). We used seeds 0–19
for each of the five fine-tuning tasks. Times include the return home and
1.2 s of settling. The maximum over all trials was 20.24 s.

| Task | Success | Mean duration |
| --- | ---: | ---: |
| Block on disc | 20/20 | 15.50 s |
| Brick in bowl | 20/20 | 15.58 s |
| Open drawer | 20/20 | 17.05 s |
| Open microwave | 20/20 | 19.80 s |
| Hang mug | 20/20 | 14.05 s |
| **Pooled** | **100/100** | **16.39 s** |

We checked the 50 Hz arm commands by first and second differences, including
stationary endpoints. Peak commanded speed was 0.938 rad/s and peak commanded
acceleration was 16.581 rad/s². These trials check demonstrator execution.
The three-method comparison below and [the fine-tuning study](franka_fast.md)
used the earlier timing settings.

## Archived three-method results

The [trial log](results/franka_trials.csv) and [summary](results/franka_summary.json)
cover 420 attempts. The initial MuJoCo joint states matched exactly across
methods for each task and seed. Each cell below contains 20 attempts.
The first table reports the fraction that met the object and motion criteria.

| Task | OCBench-style | DATAFARM | Raw TAMP |
| --- | ---: | ---: | ---: |
| Block on disc | 17/20 (85%) | 20/20 (100%) | 20/20 (100%) |
| Brick in bowl | 19/20 (95%) | 20/20 (100%) | 20/20 (100%) |
| Open drawer | 20/20 (100%) | 18/20 (90%) | 20/20 (100%) |
| Close drawer | 17/20 (85%) | 18/20 (90%) | 20/20 (100%) |
| Open microwave | 18/20 (90%) | 20/20 (100%) | 20/20 (100%) |
| Close microwave | 20/20 (100%) | 20/20 (100%) | 20/20 (100%) |
| Hang mug | 11/20 (55%) | 20/20 (100%) | 20/20 (100%) |
| **Pooled** | **122/140 (87.1%)** | **136/140 (97.1%)** | **140/140 (100%)** |

DATAFARM passed 14 more trials than the heuristic. Mug hanging accounts
for nine of those additional passes. The heuristic had the higher rate on
drawer opening. Raw TAMP passed every trial, so this experiment shows no
direct success gain for DATAFARM over that reference. Each task has only
20 paired scenes and a single object model per prop.

| Diagnostic | OCBench-style | DATAFARM | Raw TAMP |
| --- | ---: | ---: | ---: |
| Reached final state including mug height | 131/140 | 138/140 | 140/140 |
| Object goal only, ignoring mug height | 131/140 | 138/140 | 140/140 |
| Mug supported and threaded | 11/20 | 20/20 | 20/20 |
| Mean simulated time including settling, executed trials | 14.56 s | 22.39 s | 15.24 s |
| Attempts to collect 140 successful demonstrations | 162 | 145 | 140 |

The heuristic reached the required final state on nine runs that exceeded
the arm tracking threshold. One additional run failed both checks. All
nine object failures were mug trials. On seeds 1, 12 and 15 the handle
was threaded but the cup rested against the stem and a lower branch
without support from the target branch. On the bowl task all 20 bricks
settled inside, but the seed 14 trajectory had 0.183 rad peak arm error.
The heuristic retried nine of 60 lift trials, making ten retries in total.
Three of those trials passed after retrying. Neither PyRoki method replanned.

DATAFARM exceeded the tracking limit twice when opening the drawer and
rejected two plans before execution when closing it (grasp on seed 0,
retreat on seed 11). Rejections count as failures in the pooled rate.
The demonstration collection extends the seed range only where a task
needs more successes. Its extra attempts are excluded from the evaluation.

The runs used MuJoCo 3.17.0 and JAX 0.12.0.1 on CPU. Separate processes
ran disjoint subsets. Seeds fix scene inputs and heuristic draws.
Solver trajectories can vary across runs.

## Object assets

The [downloader](../examples/_franka_assets.py) verifies each object pack
before caching it under `work/assets`. This evaluation used asset version
`c9d6e9fb830f8f24`. Reports and video replays reject older scene records.
The [importer](../examples/_franka_objects.py) adapts the following models
to the Franka workspace.

- [ABC Sim](https://github.com/amazon-far/abc/blob/d0832d12651d1b260a652861a14648dc5f3660c7/abc_sim/models/assets_manifest.json)
  supplies the textured bowl (`bowl_7`, 1.35× scale), mug (`mug_12`) and
  wooden mug tree (0.85× scale). All three use the supplied convex collision
  meshes. The bowl has 32 collision pieces so a brick can settle inside.
- [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/libero/assets/articulated_objects)
  supplies the short cabinet (1.65× scale) and microwave. Both use the
  upstream visual meshes and joints, including the microwave handle STL.
  Physics uses LIBERO's hidden box and capsule collision shapes. The top
  drawer slides and the other two are fixed. We adapt joint ranges, damping
  and friction, and reverse the hinge axis to make opening positive.

The table, block, brick and target disc remain simple geometry. Scene
placement, contact paths and goal checks changed with the models, so the
earlier procedural-scene results are a separate experiment.

## Reproduce the comparison

From the repository root, run the following commands with the locked environment.
A cold cache requires network access for dependencies, Hugging Face,
GitHub and `abc-data.timehorizons.org`.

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

- `run` writes each trial under `work/franka-tiptop/<task>/<seed>/<method>/`.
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

The [upstream comparison](integration.md#differences-from-upstream) covers the
shared PyRoki planner, weights and timing. This benchmark also varies the
grasp orientation with the task and adds a 0.04 rad IK margin for drawers.
It uses sampled simulator poses and scripted task sequences throughout.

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
initial tilt and approaches the sloped branch from 85 mm away and 33 mm
above the goal. The drawer uses a side grasp. The microwave uses three
intermediate poses along the hinge arc. The heuristic allows extra time for
wrist rotation on entry and exit and for each 0.25 rad hinge segment.

**Raw TAMP** uses the example's nearest feasible IK and PyRoki
trajectory optimization. **DATAFARM** uses GMM ranking and a whole-leg encoder
cost of weight 0.3. The archived trials used 16 retiming knots, three starts and
50 iterations per segment. Current defaults are 64 knots, 16 starts and
500 iterations. Both planners use 24 IK seeds and 0.7/0.55 s close/open dwells.
The current [upstream grid](https://github.com/SamratSahoo/curobo/blob/3a90ff49eee169d9636b2a679d98457a2592fb52/src/curobo/content/configs/task/gradient_trajopt.yml)
gives each leg 31 intervals of 0.15 s for planning. Both methods set execution
time separately between gripper commands with the same 2 rad/s and 20 rad/s²
joint limits. Raw TAMP uniformly scales each clamped cubic segment using
its peak derivatives. DATAFARM optimizes a speed profile using the encoder.
The archived raw TAMP trials kept the source duration of 1.9 s per leg.
Both follow the same [task sequence](../examples/_franka_planning.py).
The comparison includes differences in motion timing, approach geometry and
feedback. It does not isolate the causal effect of any individual component.

## Success criteria

Scene parameters use NumPy seeds from the task index and trial number.
Geometry pilots used seeds 913–916. The reported evaluation uses seeds 0–19.
Pick locations vary by ±4.5 cm in X and ±6 cm in Y. Block and brick yaw vary
by ±0.25 rad. The cabinet varies by ±3.5 cm in X and ±4 cm in Y. The
microwave varies by ±2.5 cm in X and ±6 cm in Y.

| Task | Required final state |
| --- | --- |
| Block on disc | Center within 47 mm of disc center in XY and within 8 mm of 36 mm height |
| Brick in bowl | Bowl contact, center within 55 mm of bowl center in XY and between 20 and 75 mm high |
| Open or close drawer | Within 14 mm of the requested end of the 140 mm slide |
| Open or close microwave | Within 0.1 rad of the requested end of the 1 rad hinge |
| Hang mug | Support from the upper left branch, branch axis crossing the handle opening and mug center above 70 mm |

The hanging test intersects the finite branch axis with a window in the
handle plane in mug coordinates. The mug must be threaded at the end.
To allow for intermittent contact while swinging, support requires contact
with that branch at the end or at least five ticks of threaded contact in
the last 25 control ticks (0.5 s).

`reached` records the final state criterion. The primary `success` also
requires a completed plan, no unintended robot penetration over 1 mm, arm
position limit violations at most 0.002 rad, and peak arm tracking error at
control ticks at most 0.15 rad. Intended gripper contact with the manipulated
item or handle is allowed. The checks apply to simulation only.

The additional `object_goal` sensitivity analysis counts the final object
state alone and drops the mug center-height check while retaining support
and threading.
