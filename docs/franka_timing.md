# DATAFARM retiming ablation on Franka

This historical ablation used learned encoder retiming on both sides.
The **modified** condition was the previous PyRoki implementation.
The **upstream** condition ran the
[TiPToP encoder retimer](https://github.com/SamratSahoo/tiptop/blob/013c27a48389db70208f9edb696d137dd5137f02/tiptop/encoder_retiming.py)
on the **same DATAFARM plans**. The question is how our changes affect
π₀-FAST's predictions of recorded human actions and its success in simulation.

## Policy results

**TiPToP gave the lowest human action loss at 100 demonstrations per task
in all four training settings.** At smaller budgets the answer depends on
the setting. With DROID initialization our changes improved single-task
prediction at 10, 25 and 50 demos by 0.107, 0.050 and 0.027 nats per
token. At 100 demos TiPToP led by 0.020. For DROID multitask training,
our changes helped most at 10 demos (0.243 nats), the middle two
intervals covered zero and TiPToP led by 0.100 at 100 demos.

The table shows **100 demos per task**. Each difference is modified
minus TiPToP with a paired 95% confidence interval. For loss, a positive
difference favors TiPToP. For success it favors the modified retimer.

| Initialization and scope | Modified loss | TiPToP loss | Loss difference, nats/token | Success difference, percentage points |
| --- | ---: | ---: | ---: | ---: |
| Base single | 5.068 | 4.985 | +0.083 [0.050, 0.117] | −14 [−26, −2] |
| Base multi | 5.305 | 4.998 | +0.307 [0.268, 0.346] | −6 [−17, 5] |
| DROID single | 3.213 | 3.193 | +0.020 [0.008, 0.032] | −6 [−16, 4] |
| DROID multi | 3.573 | 3.473 | +0.100 [0.079, 0.121] | −8 [−18, 2] |

The untuned DROID checkpoint scored 3.335. The TiPToP single-task
models improved on it by 0.141 nats per token (95% CI 0.098–0.185).
Our modified single-task models improved by 0.122 (0.081–0.162).
Both multitask models remained above the untuned loss.

![Paired changes in human action loss and simulation success](results/franka_timing/timing.png)

**Simulation success at 100 demos per task** is shown below as modified
and TiPToP wins, in that order. Each task has 20 matched trials. The
single-task columns combine five separately trained policies. Each
multitask column compares two policies trained on all five tasks.

| Task | Base single | Base multi | DROID single | DROID multi |
| --- | ---: | ---: | ---: | ---: |
| Block on disc | 16 / 18 | 18 / 20 | 17 / 20 | 19 / 20 |
| Brick in bowl | 13 / 17 | 12 / 19 | 17 / 20 | 17 / 20 |
| Open drawer | 1 / 3 | 6 / 1 | 3 / 1 | 5 / 4 |
| Open microwave | 6 / 14 | 15 / 16 | 13 / 13 | 10 / 17 |
| Hang mug | 10 / 8 | 11 / 12 | 10 / 12 | 11 / 9 |
| **Pooled** | **46% / 60%** | **62% / 68%** | **60% / 66%** | **62% / 70%** |

Across all budgets and scopes, TiPToP led with base initialization on
both human loss (7.469 vs 7.561) and success (313/800 vs 222/800).
Exhausted FAST retries ended 225 TiPToP trials and 319 modified trials.
With DROID initialization the modified retimer had slightly lower
average loss (4.314 vs 4.351), driven by low budgets. Success was
322/800 vs 331/800, a difference of −1.1 points (95% CI −5.4 to +3.0).
All failures count, including the 229 modified and 239 TiPToP trials
that exhausted retries with DROID initialization.

The [18-page report](results/franka_timing/franka-fast-comparison.pdf)
includes line plots for each task, both initializations and decoding.
The [base overview](results/franka_timing/base_overview.png) and
[DROID overview](results/franka_timing/droid_overview.png) show absolute
rates and losses. The tables include per-task scores
([base](results/franka_timing/base_policy.csv), [DROID](results/franka_timing/droid_policy.csv)),
pooled scores ([base](results/franka_timing/base_pooled.csv),
[DROID](results/franka_timing/droid_pooled.csv)), pointwise 95% intervals
([base](results/franka_timing/base_intervals.csv), [DROID](results/franka_timing/droid_intervals.csv))
and [paired differences](results/franka_timing/paired.csv).
In the CSVs, `datafarm` means modified and `datafarm_tiptop` uses TiPToP.

We weight tasks equally. Paired intervals use 10,000 bootstrap draws
of matched human episodes or simulation scenes within task. For the
overall comparison we average repeated measurements of each episode or
scene across settings before resampling. The intervals quantify evaluation
sampling for these fitted policies. They exclude variation from training
seeds and task selection and have no multiple-comparison adjustment.
Individual task success curves use Wilson intervals.

## What changes

| Setting | Modified | TiPToP |
| --- | --- | --- |
| Clock interpolation | Quintic | Piecewise linear |
| Knots / starts / Adam steps per stroke | 16 / 3 / 50 | 64 / 16 / 500 |
| Profile / duration learning rates | 0.02 / 0.005 | 0.08 / 0.0375 |
| Duration relative to input | 0.7–3× | 0.2–2× |
| Path smoothing | 0 | 0.0003 |
| Speed target next to gripper events | 0 | 0.07 rad/s |
| Additional penalties | Profile variation, deviation from uniform timing, duration, acceleration, jerk | None |
| Candidate selection | Initial, best and final iterates scored with regularization | Final candidates ranked by emitted encoder cost |

The [historical adapter](https://github.com/abhaybd/DataFarm-PyRoki/blob/f7e9027768e6152025b0b6c9d3c4d812848c204a/examples/_franka_tiptop.py) calls the pinned upstream
optimizer and spline code directly. It supplies a CPU PyTorch scorer with
the converted encoder weights and the same motion channels in place of
the cuRobo loader. We use the DROID cluster mean as the target. The
smoothing and gripper settings follow the [released task configuration](https://github.com/SamratSahoo/DATAFARM/blob/fd403ea6eb16163261a13439fe9bbc10a980f50d/data_collection/configs/place_toys_on_plate.yaml).
An infeasible stroke rejects that attempt. No fallback to an unretimed
path enters the data. The comparison measures the combined changes,
including optimization effort, smoothing and numerical implementation.
It cannot attribute an effect to any one penalty.

## What stays fixed

In this ablation [TaskPlanner](https://github.com/abhaybd/DataFarm-PyRoki/blob/f7e9027768e6152025b0b6c9d3c4d812848c204a/examples/_franka_planning.py) solved each
scene once with 20 waypoints per leg spaced 0.10 s apart.
Both retimers receive the same IK decisions, joint waypoints, interpolation
and three strokes separated by identical gripper commands. Smoothing can
change the path after this split. Both use the frozen DROID motion encoder,
0.8–20 s absolute bounds per stroke, 2 rad/s and 20 rad/s² joint caps and
the same 50 Hz MuJoCo position controller. The close and open dwells are
0.70 and 0.55 s, followed later by 1.20 s of settling at home.

**Duration is an outcome.** We keep every trace at its natural speed and
sample actions at 15 Hz. The training sampler draws a task, then an
episode, then an observation uniformly. A slower episode offers more
possible observations but has the same probability of being drawn.

For each task we use the first 100 seeds in ascending order where both
demonstrators pass the [physical checks](franka_benchmark.md#success-criteria).
The smaller budgets use the first 10, 25 or 50 pairs. This estimates the
effect on jointly successful scenes. We retrain the modified condition
as well because fresh planner solves can produce different paths.
The [original three-generator study](franka_fast.md) remains separate.
Its modified training set shares 492 of 500 scene seeds with this
experiment. Even on the same seed, geometric solves can vary between
runs. Use the newly paired policies for the retimer comparison.

The [training and evaluation protocol](franka_fast.md#training-and-observations)
is unchanged. Each of two initializations, two retimers and four budgets
gets five single-task models (3,000 updates each) and one multitask model
(15,000 updates). All parameters are trained, with batch size 8 and
seed 42. Each model sees only simulated data during fine-tuning.
We evaluate on seeds 10000–10019 per task, with up to three extra FAST
draws after a malformed decode. Human action loss is teacher-forced
negative log likelihood in nats per token over 16 windows per episode
on 97 related DROID episodes. Lower loss means better human action
prediction. Real-world success and human preferences are unmeasured.

## Demonstrations

Both versions passed the **same 485 of 500** [initial attempts](results/franka_timing/trials.csv).
The [training set](results/franka_timing/demos.csv) continues through seed
116 for the drawer and 100 for the microwave to obtain 100 pairs per task.
For all 500 pairs we checked the saved IK and leg records, starting states,
gripper schedules and three timing records per side. The [recorded durations](results/franka_timing/durations.csv)
include settling. Our changes lengthened 465 of the 500 demonstrations,
by 2.60 s on average across all pairs (paired 95% bootstrap CI 2.45–2.75 s).

| Task | Accepted by both, first 100 | Modified mean duration | TiPToP mean duration |
| --- | ---: | ---: | ---: |
| Block on disc | 100 | 21.35 s | 19.05 s |
| Brick in bowl | 100 | 21.70 s | 18.07 s |
| Open drawer | 86 | 21.21 s | 19.91 s |
| Open microwave | 99 | 24.04 s | 21.47 s |
| Hang mug | 100 | 20.01 s | 16.80 s |
| **Pooled** | **485/500** | **21.66 s** | **19.06 s** |

## Recovering the modified retimer

The active [JAX retimer](retiming.md) now follows TiPToP. The earlier
code, training scripts, tests and exact settings are preserved by the
`archive/franka-retiming-ablation` tag at
[commit f7e9027](https://github.com/abhaybd/DataFarm-PyRoki/tree/f7e9027768e6152025b0b6c9d3c4d812848c204a).
To inspect or rerun that version without changing the current checkout,
create a separate worktree and run the reproduction steps there.

```sh
git fetch origin tag archive/franka-retiming-ablation
git worktree add --detach ../DataFarm-retiming-ablation f7e9027768e6152025b0b6c9d3c4d812848c204a
cd ../DataFarm-retiming-ablation
```

The previous [retiming implementation](https://github.com/abhaybd/DataFarm-PyRoki/blob/f7e9027768e6152025b0b6c9d3c4d812848c204a/src/datafarm_pyroki/retiming.py)
retained the complete unsmoothed path separately from the clock knots.
It interpolated progress with monotone quintic Bézier segments, using
the smaller adjacent slope and zero second derivatives at the joins.
At rest boundaries the first derivative was zero too. It kept initial,
best and final Adam iterates, checked interval velocities, and recomputed
acceleration after pinning the endpoint velocities.

To reconstruct the former objective, let `l` be the log of the normalized
time shares and `K` the knot count. Add these terms to the encoder cost
and the boundary loss (weight 50) during optimization and final ranking.

| Term | Weighted contribution |
| --- | --- |
| Profile variation | `0.1 * mean(((K-2) * diff(l))**2)` |
| Profile deviation | `0.5 * var(l)` |
| Duration | `2.0 * duration / source_duration` |
| Acceleration | `0.1 * mean(acceleration**2)` |
| Jerk | `0.01 * mean(jerk**2)` |

The last two terms used forward differences over all robot coordinates
at 50 Hz with padding masked during optimization and the actual emitted
timestep for final ranking. The table above gives the benchmark settings.
The old three-cube demo used eight starts and 250 steps. The old standalone
library defaulted to 64 knots, 16 starts, 500 steps and 0.2–2× duration.
See the [original notes](https://github.com/abhaybd/DataFarm-PyRoki/blob/f7e9027768e6152025b0b6c9d3c4d812848c204a/docs/retiming.md)
for implementation details.

## Reproduction

Use the [benchmark environment](franka_benchmark.md#reproduce-the-comparison)
with the development dependencies for PyTorch. Fetch the two MIT-licensed
TiPToP modules into a separate import directory. The adapter checks their
SHA256 hashes. Keep the source and generated trajectories outside Git.

```sh
rev=013c27a48389db70208f9edb696d137dd5137f02
mkdir -p work/timing-src/tiptop
for module in encoder_retiming trajectory_blending
do
  curl -fsSL "https://raw.githubusercontent.com/SamratSahoo/tiptop/$rev/tiptop/$module.py" \
    -o "work/timing-src/tiptop/$module.py"
done
export PYTHONPATH=examples:tests:work/timing-src
common=(--output work/clock-pairs --methods datafarm datafarm_tiptop
        --tasks block bowl open_drawer open_microwave mug --trials 100)
.venv/bin/python examples/franka_benchmark.py demos "${common[@]}" --max-attempts 1000
.venv/bin/python examples/franka_benchmark.py report "${common[@]}"
```

For parallel generation use `run` with disjoint task and seed ranges
before `demos`. Preserve each scene's `geometry.npz`. The report uses the
first 100 attempts per task, including rejections.

On Della use fresh sibling directories `franka-fast-timing` and
`franka-fast-timing-droid`. Follow the [original setup](franka_fast.md#reproduction-on-della)
for the two initializations. Reuse the assets, human probes, checkpoint
caches and each initialization's untuned `rollouts/base`. Copy the
paired task directories to `work/franka-assets` in the first root and
share a new `work/fast-v1` directory across the two roots. Stage the
examples in each root. From the first root submit
`bash examples/franka_fast/timing.sh 10`, then repeat for 25, 50 and
100 in order after each preceding render array completes. The script
renders only the new episodes and chains training to evaluation.

Copy the run logs, manifests, probe scores and rollouts as in the
[original analysis](franka_fast.md#paired-comparisons-figures-and-evaluation-videos)
using `work/timing` and `work/timing-droid`. Include the untuned results.
Use the plotting environment for the first two commands and the
simulation environment for video replay.

```sh
python examples/franka_fast/paired.py --timing-pairs --root work/timing --droid work/timing-droid
python examples/franka_fast/figures.py --root work/timing --droid work/timing-droid
PYTHONPATH=examples MUJOCO_GL=egl python examples/franka_fast/videos.py \
  --root work/timing-droid --timing-pairs --scope single --budget 100
```
