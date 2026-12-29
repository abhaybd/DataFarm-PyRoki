# Zero-shot pick-and-place with π₀-FAST-DROID

The question is whether a policy trained on human demonstrations can still
pick up and place a block after a full fine-tune on microwave opening.
The [earlier screen](franka_retention.md) found frequent reaches, even
when the prompt asked for something else. Here the robot needs to lift the
object and leave it at the requested destination.

## Paired zero-shot screen

![Close, lift and placement rates with 95% Wilson intervals](results/franka_retention/renderer/phases.png)

Each cell uses the same 20 scenes per renderer, split evenly between the
two rigs. The first three columns below measure complete pick-and-place.
The final two count passes under the original motion checks. The
difference is Filament minus Classic in percentage points with a paired
95% bootstrap interval, stratified by rig.

| Task | Classic | Filament | Difference | Classic passes | Filament passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cube onto disc | 1/20 | 3/20 | +10 [−10, 30] | 0/20 | 2/20 |
| Brick into bowl | 1/20 | 9/20 | +40 [20, 60] | 1/20 | 4/20 |
| Tall block into bowl | 7/20 | 15/20 | +40 [15, 65] | 2/20 | 3/20 |
| Pooled | 9/60 | 27/60 | +30 | 3/60 | 9/60 |

The [trial records](results/franka_retention/renderer/trials.csv),
[summary with Wilson intervals](results/franka_retention/renderer/summary.csv)
and [paired changes](results/franka_retention/renderer/paired.csv)
include seeds 10000–10019. On the tall block, one additional Filament
placement was followed by exhausted decode retries. It counts as a
failure. Twelve completed placements failed the tracking check. The
screen is exploratory and its intervals do not account for task selection.

## What the checkpoint sees

![Classic and Filament, same scene and calibration](results/franka_retention/block_compare.png)

![Brick and ABC Sim bowl](results/franka_retention/bowl_compare.png)

![Tall block with textured work surface](results/franka_retention/tabletop_compare.png)

The stills and videos replay saved states at 640 × 360 per camera.
The paired test uses [MuJoCo 4.2.0](https://pypi.org/project/mujoco/4.2.0/)
on both sides. Classic uses the existing OpenGL settings with shadows off.
[Filament](https://mujoco.readthedocs.io/en/latest/programming/rendering.html)
uses native Vulkan with shadows and postprocessing. Geometry, lighting
definitions, control, reset, prompts and physics version match within each
pair. This tests the rendering pipelines together, including shadow and
material handling. Both receive a single exterior left-eye view and a
wrist left-eye view. The policy gets no depth or segmentation.

We rechecked all four lenses against the [raw DROID calibration records](https://huggingface.co/KarlP/droid/tree/bcb840c3b496533e0adf548a54b51f2f00057837)
for the two [selected episodes](franka_retention.md#camera-setup).
The DROID [camera reader](https://github.com/droid-dataset/droid/blob/33ae6a67274f36d2e29525b86f23a56616ef43a7/droid/camera_utils/camera_readers/zed_camera.py)
uses HD720 by default. The rectified left images are 1280 × 720, with
zero distortion coefficients. All numbers below are in native pixels.

| Rig | Camera | fx = fy | cx | cy | Horizontal × vertical field of view |
| --- | --- | ---: | ---: | ---: | ---: |
| Right | Exterior ZED 2 | 523.95 | 645.32 | 365.48 | 101.4° × 69.0° |
| Right | Wrist ZED Mini | 731.47 | 646.27 | 356.00 | 82.4° × 52.4° |
| Left | Exterior ZED 2 | 524.37 | 639.78 | 370.28 | 101.3° × 68.9° |
| Left | Wrist ZED Mini | 732.20 | 640.04 | 365.79 | 82.3° × 52.4° |

The [camera check](../examples/franka_fast/check_droid_rgb.py) verifies
the serials, four raw intrinsics, base poses and
[CLOAK wrist poses](https://github.com/Stanford-TML/cloak/tree/b32882b019c19f6d660bcb51449f80d00db11050/assets).
A separate test moves the arm and checks the rigid flange transform.
With a flat nine-point target at 1 m, the largest center error over all
72 projections was 0.56 native pixels or less on local Mesa. The RGB
output after resizing exactly matched the installed OpenPI client on
every tested image. The [OpenPI DROID example](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/examples/droid/main.py)
uses bilinear resize to 224 × 126 with 49 rows of black padding on both
sides vertically. FAST's black second exterior slot remains unmasked.
The earlier 320 × 180 pinholes were correctly scaled. The new runs render
at 1280 × 720 before preprocessing, which changes sampling detail.

These checks establish geometric consistency. They do not establish that
the images or trajectories are in distribution. The simulation omits
exposure adaptation, camera delay, video compression, real backgrounds
and the physical camera housings. DROID includes many more camera poses.

## Scoring and controls

Each run gets 30 s at 15 Hz plus 1.2 s to settle. Invalid FAST chunks
are resampled up to three times on the same observation. Every scene,
including a failure to decode, stays in the denominator. We report
both the original benchmark pass and an explicit pick-and-place event.

* **Close** requires at least one close command.
* **Lift** requires the object's center to rise more than 5 cm above reset
  for at least five consecutive 50 Hz samples while commanded closed.
  This is a kinematic proxy for carrying the object.
* **Place** requires a lift, the final physical goal and an open command
  with both driver angles below 0.1 rad at the end.
  An aborted rollout always fails this metric.
* **Goal** only checks where the object settled. **Pass** adds the original
  collision, tracking, joint-limit and decoding checks to the goal.
  A tracking error over 0.15 rad can invalidate a completed placement.

The cube is 4 cm on a side and the disc is 15 cm across. The brick is
4 × 5.8 × 4 cm. The extra tabletop scene uses a 4.5 × 4.5 × 7 cm block
and a shorter transfer, a [Poly Haven Wood Table 001](https://polyhaven.com/a/wood_table_001)
surface, different lighting and a more explicit prompt. Both bowl scenes
use the ABC Sim bowl mesh and its collision decomposition. The tabletop
probe changes several factors together. We rechecked all tabletop final
poses using bowl contact, a 5.5 cm horizontal tolerance and the same
5.5 cm vertical allowance above the block's half-height. A centered,
upright tall block settles at about 7.8 cm, above the shorter brick's
7.5 cm cutoff. The original brick criterion is unchanged.

The default controller holds eight predictions per query. A separate
test replans after four. Both use the same 15 Hz clock. The optional
[hybrid controller](../examples/franka_fast/droid_impedance.py) uses
[DROID Panda gains](https://github.com/droid-dataset/droid/blob/33ae6a67274f36d2e29525b86f23a56616ef43a7/config/panda/franka_hardware.yaml)
and [Polymetis hybrid PD feedback](https://github.com/facebookresearch/fairo/blob/0a01a7fa7a7c65b2f9a3aebf5e79040940daf9d2/polymetis/polymetis/python/torchcontrol/modules/feedback.py)
at 1 kHz. The arm receives torques with gravity compensation, flange
Jacobian feedback and a Coriolis term from the simulated arm and hand.
It remains an approximation. Hardware uses a bare-arm control model,
additional filtering and protective limits. This sensitivity test also
changes the physics step and passive damping. The Robotiq actuator
model stays the same throughout.

## Reproduction

Start from the isolated DROID root described in the [retention protocol](franka_retention.md).
Install the two 4.2.0 wheels into a separate directory with the same
Python ABI as the policy environment. The Della script expects
`work/mj4-311` ahead of the old physics package on the import path.
Precache the table texture on a networked machine before scheduling.
The calibration directory contains `intrinsics.json`, `camera_serials.json`,
`cam2base_extrinsics.json` and `droid_wrist_extrinsics.json` from the
linked sources. Omit the calibration argument to check just projection
and preprocessing.

```bash
source examples/franka_fast/runtime.sh
uv pip install --python "$PY" --target work/mj4-311 --no-deps mujoco-core==4.2.0 mujoco-studio==4.2.0
export PYTHONPATH="$PWD/work/mj4-311:$PYTHONPATH"
"$PY" examples/franka_fast/check_droid_rgb.py --calibration work/retention
"$PY" -c 'from droid_table import texture; from pathlib import Path; texture(Path("work/assets"))'
for mode in classic filament; do
  for task in block bowl tabletop; do
    sbatch examples/franka_fast/retention_rgb.sh "$mode" "$task"
  done
  sbatch examples/franka_fast/retention_rgb.sh "$mode" tabletop --chunk 4 --output "rgb/$mode-4"
  for task in bowl tabletop; do
    sbatch examples/franka_fast/retention_rgb.sh "$mode" "$task" --hybrid --output "rgb/$mode-hybrid"
  done
  for seed in 13000 13020 13040; do
    sbatch examples/franka_fast/retention_rgb.sh "$mode" bowl --start "$seed"
  done
done
```

After completion, run the reporting commands from the experiment root.
The plot uses Matplotlib. Video replay uses imageio with PyAV and the
DejaVu Sans font. All examples show a chosen Filament success paired with
the same Classic scene. The CSVs include all trials.

```bash
here=examples/franka_fast
"$PY" "$here/retention_rgb_report.py" --tasks block bowl tabletop --out renderer
"$PY" "$here/retention_rgb_plot.py" renderer
"$PY" "$here/retention_rgb_report.py" --tasks bowl tabletop --conditions classic-hybrid filament-hybrid --out hybrid
"$PY" "$here/retention_rgb_report.py" --tasks tabletop --conditions classic-4 filament-4 --out shorter
"$PY" "$here/retention_rgb_video.py" block 10006 block_compare.mp4
"$PY" "$here/retention_rgb_video.py" bowl 10004 bowl_compare.mp4
"$PY" "$here/retention_rgb_video.py" tabletop 10002 tabletop_compare.mp4
```
