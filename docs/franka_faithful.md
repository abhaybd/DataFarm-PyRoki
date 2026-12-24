# Franka with the JAX TiPToP retimer and the upstream planning grid

“Faithful DATAFARM” here uses [32 waypoints per leg at 0.15 s](integration.md#differences-from-upstream)
and the [JAX port of TiPToP](retiming.md) with the converted Franka checkpoints.
The PyRoki planner and task implementations still differ from upstream.
The [earlier retiming ablation](franka_timing.md) compared clocks on the same
20-waypoint plans. This experiment regenerates the plans, so a change in
performance cannot be attributed to retiming alone.

## Policy results

**For human action prediction, the strongest result was DROID initialization
with single-task training on 100 faithful demos.** The five-task mean was
**3.073 nats per target token** on related human episodes. The untuned
DROID checkpoint scored 3.335. The paired difference was −0.262
(95% CI −0.304 to −0.220). Loss decreased on every task. The independent
DROID Toys probe also improved by 0.305 nats. Multitask DROID at the
same budget was close to untuned on the task-related probe (difference
+0.004, CI −0.065 to +0.075).

**For simulation success, base multitask training had the highest observed
score at 78/100.** The difference from OCBench in that setting was +8
percentage points (95% CI −1 to +18). DROID single-task training passed
76/100, +7 points relative to OCBench (−3 to +17). Both estimates are
consistent with a tie. The weakest task was drawer opening.

[All 17 pages of line plots with 95% intervals](results/franka_faithful/franka-fast-comparison.pdf)
include individual tasks, initialization effects, goal attainment, decoding
and DROID Toys. The plots combine 48 new models and 1,600 new policy trials
with the 96 archived controls and their 3,200 trials.

![DROID initialization, pooled success and human action loss](results/franka_faithful/droid_overview.png)

![Base initialization, pooled success and human action loss](results/franka_faithful/base_overview.png)

### Scaling from 10 to 100 demos

Faithful DATAFARM had the largest observed reduction in human loss in
all four training settings. It also had the lowest loss at both 50 and
100 demos in every setting. At 10 demos, fixed-time TAMP had the most
simulation successes in every setting and the lowest loss in three of
four. With only 10 demos, the two single-task DATAFARM conditions
exhausted their FAST retries in 148 of 200 trials. At 100 demos this
fell to 1 of 200. The success curves capture changes in decoding
reliability as well as physical execution.

The table gives the observed change in success in percentage points and
the reduction in human loss in nats per token. Larger is better for both.
The [paired changes](results/franka_faithful/changes.csv) give 95% intervals
and use signed differences (100 minus 10).

| Initialization and training | Faithful success | OCBench success | TAMP success | Faithful loss reduction | OCBench reduction | TAMP reduction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base single | +63 | +59 | +36 | 4.327 | 3.579 | 1.929 |
| Base multi | +65 | +59 | +34 | 5.541 | 3.858 | 2.052 |
| DROID single | +63 | +56 | +31 | 1.419 | 1.111 | 0.528 |
| DROID multi | +45 | +58 | +23 | 2.512 | 2.194 | 1.166 |

### Faithful DATAFARM by task

The task columns count successes out of 20. Each pooled score is out of
100. The loss column gives the five-task mean on the human episodes.

| Initialization | Training | Demos/task | Block | Bowl | Drawer | Microwave | Mug | Pooled | Loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | single | 10 | 0 | 0 | 0 | 3 | 0 | 3% | 8.980 |
| Base | single | 25 | 4 | 5 | 1 | 3 | 0 | 13% | 7.919 |
| Base | single | 50 | 15 | 14 | 2 | 11 | 5 | 47% | 5.907 |
| Base | single | 100 | 18 | 19 | 6 | 15 | 8 | 66% | 4.653 |
| Base | multi | 10 | 1 | 6 | 0 | 4 | 2 | 13% | 10.214 |
| Base | multi | 25 | 16 | 11 | 0 | 18 | 3 | 48% | 8.797 |
| Base | multi | 50 | 18 | 19 | 2 | 19 | 6 | 64% | 6.306 |
| Base | multi | 100 | 19 | 20 | 5 | 20 | 14 | 78% | 4.673 |
| DROID | single | 10 | 1 | 3 | 0 | 8 | 1 | 13% | 4.492 |
| DROID | single | 25 | 5 | 3 | 3 | 8 | 3 | 22% | 4.146 |
| DROID | single | 50 | 15 | 18 | 5 | 18 | 9 | 65% | 3.536 |
| DROID | single | 100 | 17 | 19 | 7 | 18 | 15 | 76% | 3.073 |
| DROID | multi | 10 | 9 | 4 | 0 | 13 | 0 | 26% | 5.851 |
| DROID | multi | 25 | 16 | 16 | 0 | 13 | 5 | 50% | 5.184 |
| DROID | multi | 50 | 18 | 15 | 2 | 17 | 6 | 58% | 4.055 |
| DROID | multi | 100 | 19 | 20 | 4 | 17 | 11 | 71% | 3.339 |

### Matched results at 100 demos per task

Each cell gives success per 100 trials and human loss in nats per target
token. Previous DATAFARM refers to the original modified retimer on the
older grid. Fixed-time TAMP is the original raw TAMP control.

| Initialization and training | Faithful DATAFARM | Previous DATAFARM | OCBench-style | Fixed-time TAMP |
| --- | ---: | ---: | ---: | ---: |
| Base single | 66 / 4.653 | 55 / 5.027 | 66 / 5.621 | 58 / 7.007 |
| Base multi | 78 / 4.673 | 61 / 5.393 | 70 / 6.057 | 50 / 8.009 |
| DROID single | 76 / 3.073 | 70 / 3.218 | 69 / 3.611 | 55 / 3.689 |
| DROID multi | 71 / 3.339 | 66 / 3.552 | 73 / 4.010 | 59 / 4.190 |

Compared with previous DATAFARM, the new base multitask model gained
17 points (95% CI +8 to +26). The DROID single-task gain was 6 points
(−4 to +16). Human loss decreased in all four settings, with each
paired interval excluding zero. Demonstration seeds can differ when
a generator rejects a scene. The matched units are evaluation scenes
and human episodes.

- **Base** · [per task](results/franka_faithful/base_policy.csv) · [pooled](results/franka_faithful/base_pooled.csv) · [95% intervals](results/franka_faithful/base_intervals.csv)
- **DROID** · [per task](results/franka_faithful/droid_policy.csv) · [pooled](results/franka_faithful/droid_pooled.csv) · [95% intervals](results/franka_faithful/droid_intervals.csv)
- [Paired differences between generators and initializations](results/franka_faithful/paired.csv) · [Budget and previous DATAFARM comparisons](results/franka_faithful/changes.csv)

## Demonstrator success

On the [first 100 attempts per task](results/franka_faithful/trials.csv)
the faithful demonstrator passed **461/500 (92.2%)**. Both variants in the
[earlier ablation](results/franka_timing/trials.csv) passed 485/500 (97.0%).
The paired difference was −4.8 percentage points (95% CI −6.8 to −2.8),
resampling seeds within each task. For the original [20-seed comparison](results/franka_trials.csv)
excluding the two closing tasks, faithful DATAFARM passed 91/100,
modified DATAFARM 98/100, OCBench-style 85/100 and fixed-time raw TAMP 100/100.

| Task | Faithful, seeds 0–99 | Earlier DATAFARM, seeds 0–99 | Last seed for 100 faithful demos | Mean faithful duration |
| --- | ---: | ---: | ---: | ---: |
| Block on disc | 100 | 100 | 99 | 23.42 s |
| Brick in bowl | 100 | 100 | 99 | 21.64 s |
| Open drawer | 61 | 86 | 167 | 24.02 s |
| Open microwave | 100 | 99 | 99 | 23.88 s |
| Hang mug | 100 | 100 | 99 | 19.92 s |
| **Pooled** | **461/500** | **485/500** | | **22.58 s** |

**The drawer slid back after release.** On 31 of the 39 misses the arm
completed the motion without a recorded violation. On all 31 the drawer
was open by at least 13.69 cm when the gripper received the release command.
It fell below the 12.6 cm threshold a median of 4.82 s later and ended at
a median of 9.14 cm. Four other attempts failed joint tracking and four
grasps were rejected before execution. We kept the original end-of-episode
[success criterion](../examples/_franka_tasks.py). The
[drawer traces](results/franka_faithful/drawer.csv) summarize the last
joint position at 50 Hz for the 96 executed attempts. Time zero is the
first open command after grasping.

We selected the [first 100 successful demonstrations](results/franka_faithful/demos.csv)
in seed order for each task. We checked the planner grid, three retimed
segments per episode (64 knots, 16 starts and 500 optimizer steps),
gripper commands, finite states and [durations](results/franka_faithful/durations.csv).
Episodes retain their natural length, including the return home and settling.
The rollout budget for trained policies stays at 30 s plus settling.

## Protocol and reproduction

The new runs update all 2,923,335,408 π₀-FAST parameters. Each of the two
initializations has five single-task models (3,000 steps each) and one
multitask model (15,000 steps) at each of four budgets. Multitask budgets
are **per task**. All 48 training manifests match the selected episode
prefixes. We reused the archived OCBench-style and **fixed-time** raw TAMP
runs, including their untuned references. Raw TAMP here still uses
20 waypoints at 0.10 s. The newer joint-limit clock has no role in these
policy scores. The [training recipe](franka_fast.md#training-and-observations),
assets, normalization, prompts, retry limit and [evaluation protocol](franka_fast.md#evaluation)
are unchanged.

Each setting has 100 simulation trials across five tasks (seeds 10000–10019
for each). A malformed FAST decode gets up to three additional draws.
We score human action prediction on 97 related DROID episodes (20 per
task, 17 for mug hanging), with 16 windows per episode and equal task
weights. A separate probe uses 31 DROID Toys episodes. Neither probe
was used in these fine-tunes. Pretraining overlap is unknown.
These are teacher-forced action scores on related tasks. They do not
measure human preferences or real-world success.

All intervals are pointwise 95% intervals. Per-task success uses Wilson
intervals. Pooled estimates and differences use 10,000 bootstrap draws,
resampling matched simulator seeds or human episodes within each fixed
task. A single training seed (42) means these intervals omit variability
from retraining and selecting different demonstrations.

Use the [Della setup](franka_fast.md#reproduction-on-della) with fresh
sibling roots, here `franka-fast-faithful` and `franka-fast-faithful-droid`.
From the planner environment, generate and score the demonstrations.

```bash
tasks=(block bowl open_drawer open_microwave mug)
args=(--methods datafarm --tasks "${tasks[@]}" --trials 100)
python examples/franka_benchmark.py demos "${args[@]}" --max-attempts 350
python examples/franka_benchmark.py report "${args[@]}"
```

Follow [rerun one generator](franka_fast.md#rerun-one-generator) for
each successive budget. For local analysis copy the new `runs/` (excluding
`params/`) and `rollouts/` into `work/faithful` and `work/faithful-droid`.
Preserve `initialization.txt` in the DROID directory. Include the archived
`ocbench-*` and `tamp-*` directories from the corresponding
`work/policies` or `work/policies-droid` root and the matching
`rollouts/base`. Keep the old DATAFARM runs in the original roots.

```bash
roots=(--root work/faithful --droid work/faithful-droid)
python examples/franka_fast/paired.py "${roots[@]}" --previous work/policies work/policies-droid
python examples/franka_fast/figures.py "${roots[@]}" --faithful
PYTHONPATH=examples MUJOCO_GL=egl python examples/franka_fast/videos.py \
  --root work/faithful-droid --faithful --budget 100 --scope single --seed 10000
```

For the other replays, vary the root, budget and scope (`single` or `all`).
Videos show the same first evaluation seed at 4× speed, including failures.
