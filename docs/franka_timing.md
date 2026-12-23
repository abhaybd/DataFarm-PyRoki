# DATAFARM retiming ablation on Franka

Both demonstrators use learned encoder retiming. We compare the
[PyRoki implementation](retiming.md) against the
[TiPToP encoder retimer](https://github.com/SamratSahoo/tiptop/blob/013c27a48389db70208f9edb696d137dd5137f02/tiptop/encoder_retiming.py)
on the **same DATAFARM plans**. The question is how our changes affect
π₀-FAST's predictions of recorded human actions and its success in simulation.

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

The [adapter](../examples/_franka_tiptop.py) calls the pinned upstream
optimizer and spline code directly. It supplies a CPU PyTorch scorer with
the converted encoder weights and the same motion channels in place of
the cuRobo loader. We use the DROID cluster mean as the target. The
smoothing and gripper settings follow the [released task configuration](https://github.com/SamratSahoo/DATAFARM/blob/fd403ea6eb16163261a13439fe9bbc10a980f50d/data_collection/configs/place_toys_on_plate.yaml).
An infeasible stroke rejects that attempt. No fallback to an unretimed
path enters the data. The comparison measures the combined changes,
including optimization effort, smoothing and numerical implementation.
It cannot attribute an effect to any one penalty.

## What stays fixed

[TaskPlanner](../examples/_franka_planning.py) solves each scene once.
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
