# Measuring task retention after π₀-FAST-DROID fine-tuning

A retention experiment needs an untuned policy that already succeeds on
the held-out task. We first ran an independent zero-shot screen. We use
new seeds to confirm the selected tasks and measure whether the same
scenes still succeed after training on microwave opening. All runs start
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
joint tracking, limits, collisions and decoding over the full rollout.
A jump in the 15 Hz desired position can violate the 0.15 rad tracking
threshold even when the robot subsequently achieves the physical goal.
For the alternate drawer layout we rotated the LIBERO cabinet about its
closed handle so the top drawer slides toward the robot. The same 12.6 cm
minimum travel applies. Neither drawer layout nor mug hanging supports
a useful estimate of retention here.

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
