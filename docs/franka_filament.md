# Zero-shot pick-and-place with π₀-FAST-DROID

The question is whether a policy trained on human demonstrations can still
pick up and place a block after a full fine-tune on microwave opening.
The [earlier screen](franka_retention.md) found frequent reaches, even
when the prompt asked for something else. Here the robot needs to lift the
object and leave it at the requested destination.

## Confirmation on fresh scenes

The strongest zero-shot task was **putting a tall red block in the bowl**.
On 60 new scenes Filament gave 46 complete placements with the standard
servos and 51 with hybrid feedback. Only 8 and 7 respectively passed all
motion checks. We keep these outcomes distinct throughout.

| Task | Classic placements | Filament placements | Filament success with 95% CI | Paired gain in points with 95% CI | Strict passes, Classic / Filament |
| --- | ---: | ---: | ---: | ---: | ---: |
| Brick into bowl | 7/60 | 31/60 | 52% [39, 64] | +40 [25, 55] | 4 / 14 |
| Tall block into bowl | 12/60 | 46/60 | 77% [65, 86] | +57 [43, 70] | 4 / 8 |
| Pooled | 19/120 | 77/120 | 64% | +48 | 8 / 22 |

The table uses standard servos. Brick trials use seeds 13000–13059.
Tall-block trials use 14000–14059. Each set has 30 trials per rig.
The right and left rigs yielded 20 and 11 Filament brick placements
respectively, and 22 and 24 tall-block placements. These differ in both
the exterior and wrist calibrations. The apparent side preference on the
brick did not generalize to the taller block.

The [hybrid test](results/franka_retention/transfer/tabletop/hybrid/summary.csv)
achieved 85% [74, 92] placements with Filament. All 44 placements that
failed the stricter checks exceeded the tracking threshold. Two more
episodes ended with the object in the bowl but exhausted FAST retries.
All 51 completed placements, and all 77 standard-servo Filament placements,
had at least 100 ms of simultaneous left and right pad contact with the
raised object. The [grasp audit](../examples/franka_fast/retention_grasp_check.py)
recomputed contacts from recorded poses independently of the event scorer.

When the prompt requested placement **next to** the bowl, the in-bowl
event occurred 0/60 times in each of the three Filament tests. This
indicates instruction sensitivity. It does not show that the robot
successfully placed the block beside the bowl. On the tall-block control
with hybrid impedance the robot never achieved a qualifying lift.

## Retention after learning to open a microwave

DATAFARM retained more completed rollouts in this pilot. A separate
check of physical release found similar retention across generators.
Many decode failures came after a stable placement. This limits what
the result says about alignment with human behavior.

We used the three [full fine-tunes](franka_retention.md#microwave-training-protocol)
from the same π₀-FAST-DROID checkpoint, each trained on 50 matched microwave
demonstrations for 3,000 steps. Before and after tuning we evaluated the
same 120 fresh Filament scenes with standard servos. Neither bowl task was
used for fine-tuning. All 213 completed placements across the four policies
included simultaneous contact by both pads for at least 100 ms during lift.

![Pick-and-place rates with 95% Wilson intervals](results/franka_retention/transfer/retention.png)

| Training set | Brick / 60 | Tall block / 60 | Total / 120 | Retained / 77 | New / 43 | Strict passes / 120 | Exhausted retries / 120 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Untuned | 31 | 46 | 77 (64%) | — | — | 22 | 3 |
| OCBench | 23 | 24 | 47 (39%) | 28 (36%) | 19 | 8 | 41 |
| DATAFARM | 25 | 40 | 65 (54%) | 47 (61%) | 18 | 13 | 10 |
| TAMP | 13 | 11 | 24 (20%) | 18 (23%) | 6 | 4 | 60 |

Retention counts only the 77 scenes that the untuned model solved.
On the [brick](results/franka_retention/transfer/bowl/filament/summary.csv)
DATAFARM retained 17/31, OCBench 8/31 and TAMP 9/31. On the
[tall block](results/franka_retention/transfer/tabletop/filament/summary.csv)
the corresponding counts were 30/46, 20/46 and 9/46. The pooled difference
between DATAFARM and OCBench was +25 percentage points [8, 41] in
retention and +15 [2, 28] in overall placement rate.
The [paired intervals](results/franka_retention/transfer/methods.csv) use
10,000 bootstrap draws within task and rig, recomputing the denominator
in each draw. The [renderer and prompt contrasts](results/franka_retention/transfer/contrasts.csv)
use the same stratification. These exploratory intervals cover scene
variability for one training seed, without adjustment for multiple comparisons.

### Did the robot release the object before decoding failed?

![Stable release rates with 95% Wilson intervals](results/franka_retention/transfer/stable.png)

This secondary diagnostic checks the last available state even if the
rollout aborted. We require 100 ms of bilateral pad contact while raised
over 5 cm, the in-bowl goal at the last state, and open fingers with no
close command and less than 5 mm object displacement from its last
position throughout the final 0.5 s. We retain all 120 trials per policy.
An aborted episode never contributes to the completed-rollout rates above.

| Training set | Brick / 60 | Tall block / 60 | Stable releases / 120 | Retained / 80 | Released then exhausted retries |
| --- | ---: | ---: | ---: | ---: | ---: |
| Untuned | 32 | 48 | 80 | — | 3 |
| OCBench | 33 | 47 | 80 | 54 | 33 |
| DATAFARM | 26 | 45 | 71 | 54 | 6 |
| TAMP | 22 | 42 | 64 | 50 | 40 |

Under this definition DATAFARM and OCBench tied on previously solved scenes.
Their [paired retention difference](results/franka_retention/transfer/stable_methods.csv)
was 0 points [−15, 14]. The corresponding TAMP minus DATAFARM difference
was −5 [−18, 8]. The [brick](results/franka_retention/transfer/bowl/filament/grasp.csv)
and [tall-block](results/franka_retention/transfer/tabletop/filament/grasp.csv)
audits list the final-goal trials, including those that exhausted retries.
Pair them with the complete [brick](results/franka_retention/transfer/bowl/filament/trials.csv)
and [tall-block](results/franka_retention/transfer/tabletop/filament/trials.csv)
trial lists to recover the denominators.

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

## Controller sensitivity on the screening seeds

Each entry gives completed placements and then passes in parentheses,
out of 20 per setting. These runs reuse the original 20 scenes for each
task. They are separate from the confirmation split.

| Task and controller | Classic | Filament |
| --- | ---: | ---: |
| Brick, 8 actions per query | 1 (1) | 9 (4) |
| Brick, hybrid impedance, 8 actions | 2 (0) | 9 (1) |
| Tall block, 8 actions | 7 (2) | 15 (3) |
| Tall block, hybrid impedance, 8 actions | 9 (3) | 19 (2) |
| Tall block, 4 actions | 0 (0) | 11 (2) |

[Replanning after four actions](results/franka_retention/shorter/summary.csv)
reduced placements on this screen. With [hybrid feedback](results/franka_retention/hybrid/summary.csv)
17 of 19 Filament tall-block placements exceeded the 0.15 rad joint
tracking threshold. The controller can command up to 0.2 rad from the
current measured joint angle at each update. Tracking is checked after
each 20 ms of simulation, including the first tick after each new target.
Consequently the threshold can flag compliant motion even when the final
placement is accurate. We keep the same criterion in every condition.

## Reproducing the fresh-scene test

Use the checkpoints from the [microwave pilot](franka_retention.md#microwave-training-protocol).
Both before and after tuning, target evaluations use the same Filament
views and standard position servos. Source demonstrations and the source
evaluation use Classic. The renderer change is shared across generators,
and the paired target comparison holds it fixed. Hybrid is a zero-shot
sensitivity check only. The control prompt changes the requested
destination to **next to the bowl**. We keep scoring the in-bowl event.
Under this prompt a positive result is an unrequested placement.

```bash
here=examples/franka_fast
for task in bowl tabletop; do
  start=13000
  if [[ $task == tabletop ]]; then start=14000; fi
  for seed in "$start" "$((start+20))" "$((start+40))"; do
    for mode in classic filament; do
      sbatch "$here/retention_rgb.sh" "$mode" "$task" --start "$seed"
    done
    sbatch "$here/retention_rgb.sh" filament "beside_$task" --start "$seed"
    if [[ $task == tabletop ]]; then
      for probe in tabletop beside_tabletop; do
        sbatch "$here/retention_rgb.sh" filament "$probe" --start "$seed" --hybrid --output rgb/filament-hybrid
      done
    fi
    for method in ocbench datafarm tamp; do
      sbatch "$here/retention_rgb.sh" filament "$task" --start "$seed" --run "droid-$method-open_microwave-50"
    done
  done
done
# After all evaluations complete
"$PY" "$here/retention_transfer.py" --out transfer
"$PY" "$here/retention_grasp_check.py" transfer/{bowl,tabletop}/filament transfer/tabletop/hybrid --transfer transfer
"$PY" "$here/retention_rgb_plot.py" transfer --transfer
"$PY" "$here/retention_rgb_video.py" tabletop 14009 hybrid_prompt.mp4 --conditions filament-hybrid/untuned --control
```
