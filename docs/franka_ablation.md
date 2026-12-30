# Which OCBench heuristics help π₀-FAST-DROID?

We train on **50 microwave-opening demonstrations** and test opening
and transfer to two pick-and-place tasks. Each comparison removes one
component of the [Franka OCBench implementation](../examples/_ocbench.py).
This includes local adaptations such as rotation timing. The effects are
conditional on the other components remaining enabled. They can interact
and should not be added together.

## Results

**Keep the wrist and gripper easing and the return home for microwave
opening.** These are the two effects that survive Holm correction across
the 36 primary comparisons. We tested 38 rank-64 fits on 15,200 episodes.
At 3,000 updates the intact policies averaged **98.5%** on the microwave
and **70.5%** on held-out placement (57.5% brick and 83.5% tall block).

| Heuristic | Microwave contribution, points (95% CI) | Placement contribution, points (95% CI) |
| --- | ---: | ---: |
| Wrist and grip easing | +9.0 (+4.5 to +14) | +0.75 (−5 to +6.5) |
| Return home | +7.0 (+3 to +11) | −2.75 (−8.75 to +3.25) |
| Minimum time for translation | +5.0 (+2 to +8) | +3.75 (−2.75 to +10) |
| Variable approach depth | −0.5 (−2.5 to +1.5) | +4.75 (−1.5 to +11.25) |
| Stops at contact | 0 (−2.5 to +2.5) | −7.75 (−13.5 to −2) |

![All 18 contributions at step 3000](results/franka_retention/ablation/contributions.png)

**Opening.** With linear wrist and gripper phase, success fell to
89.5% (adjusted p = 0.012). Ending at clearance brought it to 91.5%
(adjusted p = 0.046). Removing the minimum duration based on translation
speed brought it to 93.5% (adjusted p = 0.216). The remaining 15
switches each changed mean microwave success by at most 2.5 points.
With the intact policy so close to 100%, the test has little room
to detect improvements. These comparisons include changes in duration
and the training windows sampled from a trajectory. They do not isolate
the physical reason why a return segment helps.

**Placement.** No individual heuristic had a reliable effect after
correction. The most promising follow-up is to let the position spline
choose its slopes at grasp and release. Removing the forced stops left
microwave success at 98.5% and raised pooled placement to 78.25%. The
gain was 7.5 points for seed 42 and 8 points for seed 43. Brick success
rose from 57.5% to 69.5% and tall-block success from 83.5% to 87%.
The pooled gain has a pointwise 95% interval of +2 to +13.5 points,
but its adjusted p-value is 0.466. This is an exploratory result.
We have left the default demonstrator unchanged.

![Contributions to each held-out placement task](results/franka_retention/ablation/placements.png)

**Training duration.** Approach and clearance offsets showed the
largest early effect. At step 750 they added 9.5 points on the microwave
(95% CI +5 to +14), with individual gains of 3 and 16 points. At
step 3,000 the gap was +1.5 points (−1.5 to +4.5). For wrist and grip
easing the effect went in the other direction. Both versions scored 98%
at step 750, and only the version with linear phase deteriorated markedly
by step 3,000.

![Early and final microwave effects](results/franka_retention/ablation/microwave.png)

**Reproducibility.** The intact seed-42 adapters exactly matched the
earlier rank-64 files at both steps. At step 3,000, all 100 microwave
outcomes matched the previous evaluation. Seven of the 200 placement
outcomes changed, shifting pooled success from 74.5% to 74%. Training
seed 43 gave 67%. We use the freshly evaluated intact control for each
seed. These results measure simulated task transfer and do not establish
a general preference for human-like motion.

The [effects](results/franka_retention/ablation/effects.csv) include
both training seeds, pointwise paired intervals and adjusted p-values.
The [rates](results/franka_retention/ablation/rates.csv) give counts,
Wilson intervals and FAST retry exhaustion by run and task.
The [trial records](results/franka_retention/ablation/trials.csv) include
all 15,200 outcomes. Of 885 episodes that exhausted retries, 815 retained
credit for a success.

## What changed

Each row describes the intervention. All versions use the same task poses,
control loop, IK, gripper, cameras, action conversion and random draws.
Disabling a random perturbation still consumes the draw. Durations and
observations can change as a consequence of the intervention.

| ID | Change from intact |
| --- | --- |
| flip | Disable the 15% chance of swapping the parallel jaws by rotating π. |
| yaw | Drop the ±0.08 rad grasp yaw perturbation. |
| tilt | Drop the two ±0.06 rad grasp tilt perturbations, including their downstream contribution. |
| drift | Keep the initial tilt and yaw offset throughout the pull. Keep local waypoint noise. |
| offset | Remove the lateral and along-path offsets at approach and clearance. |
| depth | Use 11.5 cm of standoff at both ends instead of drawing 9–14 cm. |
| spacing | Use fractions ¼, ½ and ¾ along the hinge without ±0.08 jitter. |
| noise | Remove local position and orientation noise at the three pull waypoints. |
| arc | Put the three intermediate positions on the straight chord. Keep hinge-based wrist rotations. |
| jitter | Remove ±100 ms waypoint timestamp jitter. |
| release | Set the nominal release interval to 0.5 s instead of drawing 0.3–0.7 s. |
| linear | Replace cubic Hermite translation with linear segments between the same waypoints. This also removes spline tangents. |
| ease | Use linear phase for the wrist SLERP and gripper command instead of quintic easing. |
| stops | Let the cubic spline estimate tangents at grasp and release. Keep the dwell waypoints. |
| gate | Disable exact tick alignment and the wait for tracking within 4 cm at approach and grasp. |
| speed | Remove the translation duration floor computed for 0.3 m/s. Keep the joint speed clamp. |
| rotation | Remove extra entry and exit time based on 1.1 rad/s wrist rotation. Keep the translation floor. |
| return | End at clearance instead of commanding home. Keep the last nominal segment and recompute its timing and spline. |

## Demonstration checks

The [screen](results/franka_retention/ablation/screen.csv) covers all 144
candidate scenes × 19 conditions. [Counts](results/franka_retention/ablation/generation.csv)
include strict acceptance at 50 Hz, strict acceptance through 15 Hz DROID
replay, and physical success through both stages. An original failure that
cannot proceed to replay counts as a failure through both stages.

We select the first 50 scenes where the intact pipeline passes both strict
checks and **every** variant opens the microwave at both rates without
a collision or joint-limit rejection. This recovered all 50 original
training scenes in their original order. For this comparison alone, a peak
tracking deviation above 0.15 rad is a diagnostic on an otherwise valid
opening. Disabling extra rotation time gives 0/144 strict passes but 144/144
physical passes. Requiring strict acceptance there would preclude a matched
comparison. The intact policy has 50/144 strict and 141/144 physical passes.
Without easing these counts are 125 and 142. Without the home return they
are 106 and 141.

The intact selection favors demonstrations that track well with the original
timing. Only two of the selected demonstrations actually flip the jaws.
None waits at a tracking gate. The gate comparison therefore measures
the effect of hitting the exact pose at a control tick. Every removal except
the jaw flip changes the 15 Hz action array on all 50 scenes.

## Training and inference

We follow the [rank-64 protocol](franka_regularization.md#low-rank-adaptation),
including a fresh intact control for each training seed, 42 and 43. Both
the adapter initialization and data sampler use that seed. Each run uses
batch size 8 and 150 warmup updates from 1e-7 to a constant 1e-5. Only
the 111,476,736 adapter parameters train.

We evaluate each policy on 100 microwave scenes at steps 750 and 3,000
and 100 scenes per placement task at step 3,000. The two held-out tasks
place a brick or a tall block in a bowl. We use the [same seeds, renderer
and task success criteria](franka_filament.md#training-and-evaluation-protocol)
as the retention experiment, including three retries for a malformed FAST
chunk. Success survives a later decoding failure. All scenes enter the
comparison, including scenes the untuned policy failed.

**Contribution** is intact success minus success with that heuristic
removed. Positive values favor keeping it. We average the two training
runs within each paired evaluation scene, then bootstrap scenes 10,000
times within each task and camera side. The two placements receive equal
weight. The 95% intervals describe scene uncertainty for these two fits.
Two training seeds provide a consistency check but cannot characterize
training variance precisely. Per-run rates use Wilson intervals.

For the 36 primary comparisons (18 switches × microwave and pooled
placement at step 3,000), we also compute a two-sided paired permutation
test under exchangeability. We swap the intact and ablated outcomes
together for both training seeds within a scene and compute the exact
distribution of the summed differences. Holm adjustment controls the
familywise error rate at 5%. Step 750 and individual placement tasks are
exploratory. Near-perfect success can give a degenerate bootstrap interval
if no paired outcomes differ. That does not establish equivalence.

## Reproduce

Run generation locally from the repository root with the Franka simulation
dependencies and cached assets. Set `REMOTE` to a fresh Della experiment
directory in `host:path` form with the same cache, assets, MuJoCo 4,
runtime and `pi0_fast_droid` initialization as the retention study.
Create `work`, `logs` and `runs` there.

```bash
export PYTHONPATH=examples:examples/franka_fast:src MUJOCO_GL=egl
python examples/franka_fast/ablation_data.py generate --workers 16
python examples/franka_fast/ablation_data.py select
rsync -at --exclude=__pycache__ examples/ "$REMOTE/examples/"
rsync -at work/ablate/selected/ "$REMOTE/work/droid-replay/"
```

From that experiment directory on Della, submit the following arrays.

```bash
set -euo pipefail
here=examples/franka_fast
render=$(sbatch --parsable "$here/ablation_render.sh")
for seed in 42 43; do
    fit=$(sbatch --parsable --dependency=afterok:"$render" --kill-on-invalid-dep=yes \
        --array=0-18 --time=02:00:00 --time-min=01:15:00 \
        "$here/train.sh" --retention --lora 64 --ablation --seed "$seed")
    for step in 3000 750; do
        last=284
        if [[ $step == 750 ]]; then last=94; fi
        sbatch --dependency=afterok:"$fit" --kill-on-invalid-dep=yes --array="0-$last%24" \
            "$here/retention_regularized.sh" ablation "$step" "$seed"
    done
done
```

Back in the local repository, sync the metadata and render the figures.

```bash
bash examples/franka_fast/retention_long_sync.sh "$REMOTE" work/ablate/experiment
PYTHONPATH=examples:examples/franka_fast python examples/franka_fast/ablation_report.py
```
