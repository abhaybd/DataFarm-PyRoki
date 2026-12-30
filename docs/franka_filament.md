# Zero-shot pick-and-place with π₀-FAST-DROID

The question is whether a policy trained on human demonstrations can still
pick up and place a block after a full fine-tune on microwave opening.
The [earlier screen](franka_retention.md) found frequent reaches, even
when the prompt asked for something else. Here the robot needs to lift the
object and leave it at the requested destination. For the constant-rate
training runs, see the [first 1,000 steps](#early-microwave-checkpoints)
and [results through step 12,000](#longer-microwave-fine-tunes).
The [weight interpolation and LoRA comparison](franka_regularization.md)
uses these policies as controls.

## Confirmation on fresh scenes

The strongest zero-shot task was **putting a tall red block in the bowl**.
On 60 new scenes Filament gave 48 placements with the standard
servos and 53 with hybrid feedback. Respectively, 9 and 8 also passed
the demonstrator motion checks. We report placement as the task metric.
Exhausting FAST retries after placement does not change that outcome.

| Task | Classic placements | Filament placements | Filament success with 95% CI | Paired gain in points with 95% CI | Strict passes, Classic / Filament |
| --- | ---: | ---: | ---: | ---: | ---: |
| Brick into bowl | 7/60 | 32/60 | 53% [41, 65] | +42 [27, 57] | 4 / 14 |
| Tall block into bowl | 13/60 | 48/60 | 80% [68, 88] | +58 [45, 70] | 4 / 9 |
| Pooled | 20/120 | 80/120 | 67% | +50 | 8 / 23 |

The table uses standard servos. Brick trials use seeds 13000–13059.
Tall-block trials use 14000–14059. Each set has 30 trials per rig.
The right and left rigs yielded 21 and 11 Filament brick placements
respectively, and 24 each for the tall block. These differ in both
the exterior and wrist calibrations. The apparent side preference on the
brick did not generalize to the taller block.

The [hybrid test](results/franka_retention/transfer/tabletop/hybrid/summary.csv)
achieved 88% [78, 94] placements with Filament, a paired gain of
8 percentage points [−5, 22] over standard servos. All 45 placements
that failed the strict checks exceeded the tracking threshold. In every
one, the largest error occurred on the first 20 ms tick after a new
target. Two placements preceded exhausted FAST retries.
All 53 hybrid placements and all 80 standard-servo Filament placements
had at least 100 ms of simultaneous left and right pad contact with the
raised object. The [grasp audit](../examples/franka_fast/retention_grasp_check.py)
recomputed contacts from recorded poses independently of the event scorer.

When the prompt requested placement **next to** the bowl, the in-bowl
event occurred 0/60 times in each of the three Filament tests. This
indicates instruction sensitivity. It does not show that the robot
successfully placed the block beside the bowl. On the tall-block control
with hybrid impedance the robot never achieved a qualifying lift.

## Pick-and-place success before and after microwave fine-tuning

**Pooled success stayed at 66.7% with OCBench. It fell to 59.2% with
DATAFARM and 57.5% with TAMP.** The largest drops were on the brick.
All three pooled changes have 95% confidence intervals that include zero.

We used the three [full fine-tunes](franka_retention.md#microwave-training-protocol)
from the same π₀-FAST-DROID checkpoint, each trained on 50 matched microwave
demonstrations for 3,000 steps. Every rate includes all evaluation scenes,
regardless of the untuned model's outcome. The same 120 fresh Filament
scenes and standard servos were used before and after tuning. Neither bowl
task was used for training. All 300 placements across the four policies
included simultaneous contact by both pads for at least 100 ms during lift.

![Success before and after fine-tuning with 95% Wilson intervals](results/franka_retention/transfer/retention.png)

| Policy | Brick into bowl | Tall block into bowl | Pooled | Pooled change in percentage points (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| Untuned | 32/60 (53.3%) | 48/60 (80.0%) | 80/120 (66.7%) | — |
| OCBench | 33/60 (55.0%) | 47/60 (78.3%) | 80/120 (66.7%) | 0.0 [−11.7, +11.7] |
| DATAFARM | 26/60 (43.3%) | 45/60 (75.0%) | 71/120 (59.2%) | −7.5 [−17.5, +2.5] |
| TAMP | 24/60 (40.0%) | 45/60 (75.0%) | 69/120 (57.5%) | −9.2 [−20.0, +1.7] |

The plot shows 95% Wilson intervals for each success rate. The
[per-task and pooled changes](results/franka_retention/transfer/methods.csv)
use 10,000 paired bootstrap draws within task and camera rig. Each draw
keeps both evaluations of a scene together. The intervals cover scene
variability for one training seed, without adjustment for multiple comparisons.
The [brick](results/franka_retention/transfer/bowl/filament/summary.csv)
and [tall-block](results/franka_retention/transfer/tabletop/filament/summary.csv)
summaries report motion checks and exhausted retries separately.

### How many releases stayed stable for half a second?

![Stable release rates with 95% Wilson intervals](results/franka_retention/transfer/stable.png)

This secondary diagnostic checks the last available state even if the
rollout aborted. We require 100 ms of bilateral pad contact while raised
over 5 cm, the in-bowl goal at the last state, and open fingers with no
close command and less than 5 mm object displacement from its last
position throughout the final 0.5 s. We retain all 120 trials per policy.
Five TAMP placements did not meet this additional stability check.

The [stable release rates](results/franka_retention/transfer/stable_methods.csv)
went from 80/120 (66.7%) before tuning to 80/120 (66.7%) with OCBench,
71/120 (59.2%) with DATAFARM and 64/120 (53.3%) with TAMP.
The [brick](results/franka_retention/transfer/bowl/filament/grasp.csv)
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
| Tall block into bowl | 7/20 | 16/20 | +45 [20, 70] | 2/20 | 4/20 |
| Pooled | 9/60 | 28/60 | +32 | 3/60 | 10/60 |

The [trial records](results/franka_retention/renderer/trials.csv),
[summary with Wilson intervals](results/franka_retention/renderer/summary.csv)
and [paired changes](results/franka_retention/renderer/paired.csv)
include seeds 10000–10019. On the tall block, one Filament
placement preceded exhausted decode retries and still counts. Twelve
completed placements failed the tracking check. The screen is exploratory
and its intervals do not account for task selection.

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
* **Place** requires a lift followed by the physical goal and an open
  command with both driver angles below 0.1 rad.
* **Goal** checks object position and, for the bowl, contact with the bowl.
  **Strict pass** adds the demonstrator collision, tracking and joint-limit
  checks to the goal. Tracking flags never reduce the placement count.

The [scorer](../examples/franka_fast/policy_score.py) uses the final settled
state for normal rollouts. If FAST exhausts its retries, it checks for
completion at the failed query or any earlier policy query, without adding
settling time. A decode failure before completion still fails the trial.
The CSVs record exhausted retries and whether they followed success separately.

### Joint tracking

The [demonstrator check](../examples/_franka_rollout.py) compares the seven
measured arm joint angles with the current position targets after every
20 ms tick. One absolute error above 0.15 rad (8.6°) flags the entire
trajectory. The [DROID controller](../examples/franka_fast/droid_sim.py)
can request a change of 0.2 rad (11.5°) relative to the measured angle
every 1/15 s. A brief lag immediately after that change can trip the check
even if the arm subsequently reaches its target. This threshold is local
to our benchmark. It measures tracking of commanded angles, independently
of whether the object was placed correctly.

### Objects and controllers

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
| Tall block, 8 actions | 7 (2) | 16 (4) |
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

## Early microwave checkpoints

**OCBench at step 750 had the highest held-out success.** It completed
71/100 brick and 90/100 tall-block placements. The pooled rate of 80.5%
was 12.5 percentage points above untuned DROID (paired 95% CI +4.5 to
+20.5). It also opened the microwave on 87/100 scenes.

**DATAFARM reached 90/100 microwave openings at step 250** (95% CI
82.6–94.5%) and completed 142/200 placements, up 3.0 points from untuned
DROID (paired 95% CI −5.5 to +11.5). Microwave success fell to 19/100 at
step 750 and rose to 36/100 at step 1,000. No DATAFARM microwave trial
in these four evaluations exhausted FAST retries. Raw TAMP peaked at 68/100
openings and stayed below the untuned placement rate at all four steps.

![Early success rates with 95% Wilson intervals](results/franka_retention/early/success.png)

Each cell gives microwave openings out of 100 followed by held-out
placements out of 200. Every scene counts regardless of whether the
untuned policy succeeded on it.

| Steps | OCBench | DATAFARM | Raw TAMP |
| ---: | ---: | ---: | ---: |
| 0 | 14 · 136 | 14 · 136 | 14 · 136 |
| 250 | 64 · 128 | 90 · 142 | 45 · 124 |
| 500 | 89 · 140 | 77 · 146 | 68 · 104 |
| 750 | 87 · 161 | 19 · 120 | 28 · 101 |
| 1,000 | 86 · 142 | 36 · 103 | 14 · 97 |
| 1,500 (original) | 87 · 119 | 74 · 99 | 36 · 101 |

### Did the earlier peaks hold up on new scenes?

The first evaluation identified two promising checkpoints. On the 80
additional microwave scenes, DATAFARM at step 250 opened 70/80 (87.5%),
following 20/20 on the original scenes. On the 80 additional placement
scenes, OCBench at step 750 completed 63/80 (78.8%) versus 56/80 (70.0%)
for untuned DROID. The paired change on the new scenes alone was +8.8
points (95% CI −2.5 to +20.0), so the size of that gain remains uncertain.

The independent [grasp audit](results/franka_retention/early/grasp.csv)
confirmed simultaneous contact with both pads during lift for at least
five consecutive ticks (100 ms) in all 1,508 successful early placements.
Of those, 1,506 also passed the secondary half-second stable-release check.
We count physical success even when a later decode exhausts retries.

### How the early checkpoints were recovered

The original training jobs first exported weights at 1,500 updates. We
reran each method from π₀-FAST-DROID through step 1,000 with the original
50 microwave demonstrations, seed 42, batch size 8 and 150-step warmup to
a constant 1e-5. We verified the sample seeds and learning rates. All
logged training losses matched through step 50. The first differences
occurred at steps 100 or 150, with a maximum absolute difference of 0.085
or less across all logged steps. The 1,500-step points come from separate
training runs and are shown for context.

The [trial records](results/franka_retention/early/trials.csv) contain
3,600 early episodes and 1,200 untuned and 1,500-step reference episodes.
All methods use the same physical goals, prompts, scenes and
cameras. The plot shows marginal Wilson 95% intervals. The
[summary](results/franka_retention/early/summary.csv) includes changes
from the untuned policy and from the 1,500-step reference, with paired
95% bootstrap intervals stratified by task and camera rig. These are
exploratory comparisons on one seed. The intervals describe scene
variation and do not adjust for selecting checkpoints on these scenes.

To reproduce the runs, use the same Della experiment directory as the
constant-rate jobs. Each replay saves to its own directory with an
`-early` suffix.

```bash
sbatch --job-name=early-droid --array=45-47 --time=02:00:00 examples/franka_fast/train.sh --retention --early --submit-evals
```

Run the [evaluation expansion](#training-and-evaluation-protocol) after
both sets of checkpoints are available. Then sync the results and fetch the early
placement trajectories for the contact check. Use the MuJoCo 4.2
environment described above for replay.

```bash
here=examples/franka_fast
root=work/retention/constant
bash "$here/retention_long_sync.sh" "$REMOTE" "$root"
rsync -at --prune-empty-dirs --include='*/' --include='*-early-step*/*/*.npz' --exclude='*' "$REMOTE/rgb/filament/" "$root/rgb/filament/"
"$PY" "$here/retention_long_report.py" "$root" --early --expanded --out "$root/early"
"$PY" "$here/retention_grasp_check.py" --root "$root/rgb" --early "$root/early"
```

## Longer microwave fine-tunes

**Longer training sharply reduced held-out pick-and-place success.**
At 12,000 steps, OCBench opened the microwave on 86/100 scenes and
DATAFARM on 68/100. Both completed 0/200 placements. TAMP opened the
microwave on 63/100 scenes and completed four placements, two of each type.
The untuned policy opened the microwave on 14/100 scenes and completed
136/200 placements.

![Microwave opening and held-out placement rates across training with 95% Wilson intervals](results/franka_retention/long/success.png)

Each cell shows microwave openings out of 100 followed by placements
out of 200 on the same scenes at every checkpoint.

| Steps | OCBench | DATAFARM | Raw TAMP |
| ---: | ---: | ---: | ---: |
| 0 | 14 · 136 | 14 · 136 | 14 · 136 |
| 1,500 | 87 · 119 | 74 · 99 | 36 · 101 |
| 3,000 | 72 · 68 | 62 · 56 | 48 · 45 |
| 6,000 | 75 · 20 | 91 · 35 | 55 · 9 |
| 9,000 | 74 · 0 | 60 · 15 | 43 · 9 |
| 12,000 | 86 · 0 | 68 · 0 | 63 · 4 |

DATAFARM at step 6,000 had the highest observed microwave success (91%)
and completed 17.5% of placements. Its step-250 replay reached 90% with
71% placement success. The [paired changes](results/franka_retention/long/summary.csv)
from 3,000 to 12,000 steps show gains in microwave success of 14 percentage
points for OCBench (95% CI +5 to +24), 6 for DATAFARM (−7 to +19) and 15
for TAMP (+4 to +26). Over the same interval, pooled placement fell by
34 points for OCBench (95% CI −40.5 to −28), 28 for DATAFARM (−34 to −22)
and 20.5 for TAMP (−26.5 to −15).

The [trial records](results/franka_retention/long/trials.csv) show that at
12,000 steps 58 of 600 placement trials exhausted FAST retries. Among the
other 542 trials, just four completed the task. Motion flags do not reduce
these physical success counts. The checkpoint comparisons are exploratory,
with one training seed and repeated use of the same scenes. The results
do not establish that the demonstrations are exhausted or that any method
is better aligned with human behavior.

### Training and evaluation protocol

The extended experiment asks whether additional updates on the same 50
demonstrations improve microwave opening and how they affect the two
held-out tasks. Each method starts from π₀-FAST-DROID with seed 42 and
batch size 8. Each run starts fresh, with continuous Adam moments, FP32
weights and sampling through step 12,000. Compare longer training with the
new 3,000-step snapshot from the same run. The earlier pilot used cosine
decay and remains a separate experiment.

The learning rate rises linearly from 1e-7 to 1e-5 over 150 updates and
then stays at **1e-5**. This preserves the pilot's peak and warmup. The
manifest records the schedule and the loss log includes the rate used
for each logged update. OpenPI's
[full DROID recipe](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/training/config.py#L832-L855)
starts from FAST-base and uses batch size 256, 1,000 warmup steps and
a constant 5e-5 afterward. A plateau here would leave open whether more
training at a different learning rate helps.

At 1,500, 3,000, 6,000, 9,000 and 12,000 steps each trainer exports a
standalone BF16 checkpoint. The initial seven batches per checkpoint
use the same 20 microwave and 60 scenes per placement task as the pilot.
Eight more batches for each checkpoint and untuned DROID add 80 microwave
and 40 scenes per placement task. Together the two plots cover 8,400
distinct rollouts across 28 policies. They share the untuned and step-1,500
evaluations.

Each policy sees the same 100 Classic microwave scenes (seeds 10000–10099),
100 Filament brick scenes (13000–13099) and 100 Filament tall-block scenes
(14000–14099). Even seeds use the right rig and odd seeds the left. The
pooled placement rate covers 200 scenes. Strict motion checks and exhausted
retries are separate diagnostics. The report publishes each task only when
its full set of scenes is available. It gives Wilson 95% intervals for
rates and paired bootstrap intervals for changes from step zero and step
3,000, stratified by task and rig.

Run from a fresh Della directory with the pilot's cache, work directory,
initialization file and Python environment. The Slurm array indices select
OCBench, DATAFARM and TAMP respectively.

```bash
mkdir -p logs runs
sbatch --job-name=const-droid --array=45-47 --time=06:00:00 examples/franka_fast/train.sh --retention --extended --submit-evals
```

After exporting all 27 checkpoints, including the [early replays](#how-the-early-checkpoints-were-recovered),
submit the 224 additional batches once in that directory.

```bash
sbatch examples/franka_fast/retention_expand.sh
```

From the local repository root, use the remote experiment directory as
`REMOTE` (in `host:path` form). The sync skips model weights and trajectories.
The report combines untuned outcomes from the pilot CSVs with the additional
untuned batches from Della.

```bash
bash examples/franka_fast/retention_long_sync.sh "$REMOTE"
PYTHONPATH=examples:examples/franka_fast python examples/franka_fast/retention_long_report.py work/retention/constant --expanded --out work/retention/constant/report
```
