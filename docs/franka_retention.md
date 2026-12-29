# Task success before and after π₀-FAST-DROID fine-tuning

We first screened for tasks that the untuned policy could solve often
enough to measure a drop in performance. The [pick-and-place study](franka_filament.md#pick-and-place-success-before-and-after-microwave-fine-tuning)
compares success across the full set of fresh evaluation scenes before
and after training on microwave opening. All runs start
from the public `pi0_fast_droid` checkpoint. The previous
[human action scores](franka_faithful.md) answer a different question.

## Selecting a task

The [screen](results/franka_retention/screen/summary.csv) used 20 scenes
per task (seeds 10000–10019), alternating right and left camera setups.
The [trial records](results/franka_retention/screen/trials.csv) include
motion failures and decode retries. No trial exhausted the three retries.
All original tasks keep their physical success criteria and the 30 s
horizon plus 1.2 s settling. The same motion checks apply to every probe.

| Task | Passes / 20 | Physical goal / 20 |
| --- | ---: | ---: |
| Knock over upright block | 9 | 13 |
| Reach above red cube | 8 | 15 |
| Touch cube | 3 | 3 |
| Brick in bowl | 1 | 3 |
| Pick up mug | 0 | 4 |
| Knock over mug | 0 | 3 |
| Open microwave | 0 | 2 |
| Pick up cube | 0 | 1 |
| Hang mug | 0 | 0 |
| Open drawer, side or front | 0 each | 0 each |
| Cube on disc, push toward disc, move cube, slide mug | 0 each | 0 each |

The goal column ignores motion violations. The pass column also checks
joint tracking, limits and collisions over the full rollout.
Exhausted retries before success fail the trial. Once the task has been
achieved, a later decode failure is logged separately. See the
[tracking check](franka_filament.md#joint-tracking) for the exact test.
A jump in the 15 Hz desired position can violate the 0.15 rad tracking
threshold even when the robot subsequently achieves the physical goal.
For the alternate drawer layout we rotated the LIBERO cabinet about its
closed handle so the top drawer slides toward the robot. The same 12.6 cm
minimum travel applies. Neither drawer layout nor mug hanging supports
a useful comparison here because both started at zero.

For reaching, the pinch site must stay within 4 cm horizontally and
2–8 cm above the cube center for at least 0.5 s continuously. The tipping
task uses a 4 × 4 × 16 cm, 160 g upright red block. The gripper must make
pad contact and the block must end on its side on the table. The two
counterfactuals use identical scenes and event detectors. They ask the
robot to reach above the green circle instead of the cube, or to pick
up the upright block instead of knocking it over. A positive detection
under the alternate instruction counts as an **unrequested event**.

## Camera setup

![DROID exterior and wrist views](results/franka_retention/cameras.png)

The [DROID rig](https://droid-dataset.github.io/) has two adjustable
ZED 2 cameras and a wrist ZED Mini. The [OpenPI client](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/examples/droid/main.py)
selects one exterior and the wrist, using the left lens of each.
We use two independent, measured pairs, one per side. Each pair belongs
to a single episode. These are different physical rigs, so differences
between sides also include the small change in wrist calibration.

| Side | DROID episode ID | Exterior serial | Wrist serial |
| --- | --- | --- | --- |
| Right | IPRL+2fe9715d+2023-08-22-23h-00m-37s | 27432424 | 12391924 |
| Left | AUTOLab+44bb9c36+2023-11-24-18h-26m-04s | 22008760 | 18026681 |

We matched [DROID camera serials and camera-to-base poses](https://huggingface.co/KarlP/droid/tree/bcb840c3b496533e0adf548a54b51f2f00057837)
to [CLOAK's rectified intrinsics and calibrated wrist poses](https://github.com/Stanford-TML/cloak/tree/b32882b019c19f6d660bcb51449f80d00db11050/assets).
Before running policies we selected central examples among high-quality
calibrations on either side looking into the workspace. The
[exact pinholes and transforms](../examples/franka_fast/droid_sim.py)
use OpenCV axes. The exterior stays fixed in the base frame. The wrist
transform follows the [unrotated flange](https://github.com/Stanford-TML/cloak/blob/b32882b019c19f6d660bcb51449f80d00db11050/examples/render_extrinsics.py)
107 mm along link 7, with the 2F-85 mount rotated 90° around that axis.
The four rendered red cube centroids at seed 10000 agree with the
analytical projections within 0.5 pixel at 320 × 180. Frames are resized
to 224 × 126 and black-padded vertically to 224 × 224.

These simulations match camera geometry and the input layout. Synthetic
materials, lighting, clutter, physics and the controller response can still
shift the observations from real DROID. We simulate rectified RGB views
only. The policy consumes no stereo depth.

## Control and training

The [new protocol](../examples/franka_fast/retention.py) uses the DROID
[reset](https://github.com/droid-dataset/droid/blob/33ae6a67274f36d2e29525b86f23a56616ef43a7/droid/robot_env.py),
the checkpoint's own normalization and the [unmasked black image slot](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/policies/droid_policy.py).
At 15 Hz the first eight actions per ten-step chunk set desired joints
relative to the measured angles using [0.2 rad per unit command](https://github.com/droid-dataset/droid/blob/33ae6a67274f36d2e29525b86f23a56616ef43a7/droid/robot_ik/robot_ik_solver.py).
Commands are clipped to ±1 and the gripper is binarized at 0.5. We
alternate three and four 50 Hz ticks to preserve the clock. The MuJoCo
position servos approximate hardware impedance. The combination of
changes prevents attributing differences from older scores to cameras alone.

## Why use a pick-and-place probe?

The [confirmation split](results/franka_retention/confirm/summary.csv)
used seeds 11000–11059. The untuned robot reached the red block on 36/60
trials when asked to reach it and 34/60 when asked for the green circle.
The upright block tipped in 15/60 requested trials and 16/60 pickup
trials. The [paired differences](results/franka_retention/contrasts.csv)
are both consistent with zero.

In a [two-block test](results/franka_retention/choice/summary.csv) on
seeds 12000–12059 we counterbalanced color placement independently of rig.
The first sustained reach had to be correct, with the same motion checks.
Only 3/60 matched scenes passed for both the red and the blue request.
A high red-block reach rate alone tells us little about instruction following.
See the [native-resolution pick-and-place study](franka_filament.md)
for placement, lift and instruction controls.

## Microwave training protocol

We matched 50 demonstration seeds across OCBench-style planning, faithful
DATAFARM and TAMP. A seed had to pass both the original execution and a
15 Hz replay for all three generators. Each action encodes the mean joint
target for its interval relative to measured joint position divided by
0.2 rad and a binary gripper command. We alternate rigs by demonstration
index. All three policies use the same DROID data transform, 320 × 180
Classic source rendering, 224 × 224 padded views, JPEG quality 95 and
the same initialization. Full fine-tuning updates all model parameters
for 3,000 steps with batch size 8 and seed 42. No held-out task data
enters training. These are single training runs per generator.
The confidence intervals describe evaluation scene uncertainty only.

[Generate and replay](../examples/franka_fast/retention_data.py) in a
separate `pi0_fast_droid` root. The [pilot script](../examples/franka_fast/retention_pilot.sh)
checks the match, renders the selected demonstrations, trains and launches
the source and original diagnostic evaluations. It requires the shared
OpenPI environment, weights, FAST tokenizer and asset caches described in
the [Franka training study](franka_fast.md). The new [renderer protocol](franka_filament.md#reproduction)
has its own output tree and uses the same three trained checkpoints.

```bash
here=examples/franka_fast
export PYTHONPATH="$PWD/src:$PWD/examples:$PWD/$here"
# Use the planner environment for generation and replay.
for method in ocbench datafarm tamp; do
  python "$here/retention_data.py" generate "$method" open_microwave 0 144
  python "$here/retention_data.py" replay "$method" open_microwave 0 144
done
bash "$here/retention_pilot.sh"
sbatch --array=0-14 "$here/retention.sh"
for seed in 11000 11020 11040; do
  sbatch --array=8,12,15,16 "$here/retention.sh" --start "$seed"
done
for seed in 12000 12020 12040; do
  sbatch --array=17,18 "$here/retention.sh" --start "$seed"
done
```

## Microwave source performance

These [source trials](results/franka_retention/source/trials.csv) use
seeds 10000–10019, disjoint from demonstration generation. The microwave
must open to within 0.1 rad of the 1 rad target. Strict passes also require
all motion checks. The [summary](results/franka_retention/source/summary.csv)
includes Wilson intervals and per-rig counts.

| Initialization or demonstration source | Strict passes | Success with 95% CI | Physical goal | FAST retries exhausted (after opening) |
| --- | ---: | ---: | ---: | ---: |
| Untuned π₀-FAST-DROID | 0/20 | 0% [0, 16] | 2 | 0 (0) |
| OCBench-style | 12/20 | 60% [39, 78] | 14 | 4 (0) |
| DATAFARM | 15/20 | 75% [53, 89] | 15 | 1 (1) |
| TAMP | 11/20 | 55% [34, 74] | 11 | 9 (7) |

One training seed and 20 scenes per method do not resolve small differences
between methods. One DATAFARM and seven TAMP trials exhausted retries
after the microwave had opened. All eight passed the motion checks and
receive credit.

```bash
source "$here/runtime.sh"
runs=(droid-{ocbench,datafarm,tamp}-open_microwave-50)
"$PY" "$here/retention_report.py" --tasks open_microwave --runs "${runs[@]}" --out source
"$PY" "$here/retention_report.py" --tasks reach topple_block reach_control topple_control --runs "${runs[@]}" --start 11000 --count 60 --out confirm
"$PY" "$here/retention_report.py" --tasks two_red two_blue --runs "${runs[@]}" --start 12000 --count 60 --out choice
"$PY" "$here/retention_contrasts.py" --runs "${runs[@]}" --out contrasts.csv
```
