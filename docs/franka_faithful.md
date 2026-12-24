# Franka with the JAX TiPToP retimer and the upstream planning grid

“Faithful DATAFARM” here uses [32 waypoints per leg at 0.15 s](integration.md#differences-from-upstream)
and the [JAX port of TiPToP](retiming.md) with the converted Franka checkpoints.
The PyRoki planner and task implementations still differ from upstream.
The [earlier retiming ablation](franka_timing.md) compared clocks on the same
20-waypoint plans. This experiment regenerates the plans, so a change in
performance cannot be attributed to retiming alone.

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
