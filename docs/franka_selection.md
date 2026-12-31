# Does selecting demonstrations by frozen policy likelihood improve transfer?

**Minimizing action NLL selected worse demonstrations for transfer on both
tasks.** After 3,000 updates, the low-NLL policies trailed the high-NLL
policies on the two held-out placements by 22 percentage points after block
training and 13.25 after microwave training. Both training seeds agreed on
the direction. The [earlier association across generators](franka_nll.md)
reversed when we used likelihood to select trajectories from one generator.

## What did the policies learn?

Each selection rule picked one successful OCBench demonstration per scene
from the same 20 candidates. We trained π₀-FAST-DROID with rank-64 LoRA on
50 demonstrations per task. The table averages two training seeds at
3,000 steps. Each fit gets 100 test scenes per task. Placement pools
the two held-out bowl tasks equally. The untuned row uses the same test
scenes from the [previous study](franka_original.md).

| Selection | Block | Placement after block | Microwave | Placement after microwave |
| --- | ---: | ---: | ---: | ---: |
| Untuned | 5% | 68% | 14% | 68% |
| Low NLL | 71% | 67.75% | 80.5% | 60% |
| Median NLL | 89% | 93% | 92.5% | 68.25% |
| High NLL | 90.5% | 89.75% | 75.5% | **73.25%** |
| Random | 89% | **93.75%** | 82% | 65% |
| DATAFARM D² | 90.5% | 87.75% | 90% | 69% |
| Robust + low | **93.5%** | 93% | **96%** | 69.75% |

Bold marks the highest observed average in each column. Robust + low
had the highest training-task average on both tasks. Its placement scores
were within four points of the highest averages. We did not adjust the
exploratory comparisons across the six selection rules for multiplicity.

The [block](results/franka_selection/block) and
[microwave](results/franka_selection/open_microwave) results include
individual trials, per-seed rates, averages and paired differences.
The plots show 95% intervals at 0, 750 and 3,000 steps. Small horizontal
offsets separate the intervals at each checkpoint. Dashed lines mark
untuned success.

### Low minus high NLL at 3,000 steps

Differences are in percentage points. The paired 95% intervals resample
test scenes while keeping the two fits together. They describe these fits
and exclude uncertainty from selecting another training set or new seeds.

| Fine-tuned on | Evaluated on | Difference (95% CI) | Seed 42 | Seed 43 |
| --- | --- | ---: | ---: | ---: |
| Block | Block | −19.5 (−27.5 to −11.5) | −30 | −9 |
| Block | Held-out placement | −22 (−27.5 to −16.25) | −27 | −17 |
| Microwave | Microwave | +5 (−2 to +12) | −12 | +22 |
| Microwave | Held-out placement | −13.25 (−19.25 to −7) | −7 | −19.5 |

### Block onto disc

![Success after block fine-tuning with 95% intervals](results/franka_selection/block/success.png)

The untuned policy scored 68% on held-out placement. Low NLL left it
close to that level at 67.75% (change −0.25 points, 95% CI −7.75 to
+7.75). The other five rules improved it to 87.75–93.75%. Most of the
gap came from the brick, where low NLL scored 56% versus 90.5% for high
and 55% untuned. This is largely a difference in positive transfer.

DATAFARM motion ranking learned block fastest at 750 steps (38.5%
versus 10% with random selection). By 3,000 steps they reached 90.5%
and 89%. Held-out placement was already 92.25% and 89.75% respectively
at 750 steps, before either fit reliably solved the training task.

### Microwave opening

![Success after microwave fine-tuning with 95% intervals](results/franka_selection/open_microwave/success.png)

The training-task comparison changed direction between seeds. Low NLL
scored 79% and 82% on opening versus 91% and 60% for high NLL.
Selecting for robustness first and then minimizing NLL reached 95% and
97%. The experiment lacks a robustness-only condition, so it cannot
identify what likelihood adds once robustness is high.

Low NLL reduced held-out placement from 68% to 60% (change −8 points,
95% CI −15 to −0.75). Brick placement fell from 55% to 40%, while tall
block placement stayed close to baseline at 80% versus 81%. High NLL
had the highest observed held-out average but the lowest opening average.
Median NLL reached 95% opening by 750 steps, ahead of both extremes.

Decode failures complicate the opening comparison. At 3,000 steps the
high-NLL policies exhausted their retries before opening in 24 of 200
trials (7 and 17 by seed), compared with 1 of 200 for low NLL. On the
held-out placements, both groups had 3 such failures out of 400.
Across all 14,400 evaluations of the 48 checkpoints, 402 trials ran
out of retries **after** success and retained their wins. Another 89
exhausted retries before success and counted as failures.

### Implications for planning

We would keep the physical constraints and test robustness to execution
errors before using action likelihood as a planning objective. Low NLL
also selected trajectories with longer token sequences and lower noisy
replay success on both tasks. This leaves several explanations for the
performance gap. The experiment measures the effect of selecting by NLL
within a fixed pool. It does not isolate parameter movement, measure
human similarity directly or test a planner that optimizes NLL online.

## Did the datasets separate?

**Yes. Every low-group demonstration scored below every high-group
demonstration within its task.** This held across all 2,500 cross-scene
pairs per task, including when we omitted padded chunks. Each of the 100
matched scenes also ordered low, median and high correctly with padding
removed. Mean separation was about five pooled standard deviations.

| Task | Low | Median | High | High − low (95% CI) | Gap without padding (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Block | 5.611 | 6.255 | 6.677 | 1.066 (0.994–1.142) | 1.067 (0.997–1.139) |
| Microwave | 4.837 | 5.481 | 5.776 | 0.939 (0.875–1.000) | 0.894 (0.837–0.950) |

We scored 77,656 block and 61,206 microwave windows from 2,000
successful demonstrations. The pool required 1,009 block attempts and
1,027 microwave attempts. There were 16,000 extra perturbation trials.

![Distribution of action likelihood for block placement](results/franka_selection/block/separation.png)

![Distribution of action likelihood for microwave opening](results/franka_selection/open_microwave/separation.png)

### Representative demonstrations

Low NLL is on the left and high NLL on the right. Both are successful
training demonstrations replayed from the saved simulation states.
Each preview shows the first pair at 3× speed from an extra camera
that lets us see the elbow. The two policies saw the same camera rig
for each scene. The wide view was only used for visualization.

**Block onto disc, scene 30**

![Block placement with two different grasp orientations](results/franka_selection/block/demo.gif)

**Microwave opening, scene 38**

![Two arm configurations reaching the same handle](results/franka_selection/open_microwave/demo.gif)

The microwave grippers reach nearly the same position at the first
close command, even though the arms take different routes. Across all
50 microwave scenes, joint 7 was positive at that command in 38 low-NLL
demonstrations and zero high-NLL demonstrations. This is a descriptive
observation about the selected motions. We have not isolated its effect
on learning.

For each camera side, we chose the shared scene closest to both groups'
medians in per-token NLL and duration. We divided each deviation by
its group's standard deviation and minimized the sum of the four
squared deviations. The full videos include both camera sides at
real speed. Each pair starts together and holds the shorter trajectory
at its last pose.

| Task | Scene | Low candidate | High candidate | Low NLL | High NLL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Block | 30 | 6 | 7 | 5.598 | 6.630 |
| Block | 21 | 15 | 5 | 5.699 | 6.732 |
| Microwave | 38 | 11 | 4 | 4.737 | 5.778 |
| Microwave | 29 | 0 | 1 | 4.790 | 5.763 |

With the candidate traces and assets in place, run the following for
the exterior and wrist views and the whole-arm view respectively.
The MP4s go to `work/selection/videos/`.

```bash
export PYTHONPATH=examples:examples/franka_fast:src
python examples/franka_fast/selection_video.py
python examples/franka_fast/selection_video.py --wide
```

### What else changed with the selection?

The columns give mean nats per FAST action token, mean codes per chunk,
mean demonstration duration in seconds and the fraction of successful
noisy replays. The last three controls can overlap the likelihood bands
by design.

| Task | Selection | NLL | Codes | Seconds | Noisy success |
| --- | --- | ---: | ---: | ---: | ---: |
| Block | Low | 5.611 | 15.03 | 15.93 | 29.25% |
| Block | Median | 6.255 | 12.33 | 15.28 | 42% |
| Block | High | 6.677 | 12.00 | 15.73 | 45.5% |
| Block | Random | 6.219 | 12.28 | 15.48 | 41.5% |
| Block | DATAFARM D² | 6.137 | 12.27 | 14.78 | 45.5% |
| Block | Robust + low | 5.981 | 12.97 | 14.92 | 57.75% |
| Microwave | Low | 4.837 | 14.99 | 15.79 | 43.75% |
| Microwave | Median | 5.481 | 14.34 | 11.35 | 82.75% |
| Microwave | High | 5.776 | 13.01 | 15.01 | 61.25% |
| Microwave | Random | 5.377 | 14.36 | 12.74 | 72% |
| Microwave | DATAFARM D² | 5.552 | 13.95 | 11.36 | 83.25% |
| Microwave | Robust + low | 5.320 | 14.91 | 11.48 | 88.75% |

Low-NLL block demonstrations averaged 0.18 grasp retries versus 0.04
in the high group. Their higher code count reverses the ordering if we
sum the payload loss within each chunk (82.31 versus 78.19 nats).
The ranking by OpenPI's full suffix training loss agrees with per-code
NLL for both tasks. Low-NLL microwave demonstrations also attracted
more tracking flags. Only 3 of 50 passed every strict motion check
versus 22 of 50 high-NLL demonstrations. All reached the task goal
under both rollout clocks. Conditioning on robustness changed the
selected candidate in 46 block scenes and 47 microwave scenes.

The [block](results/franka_selection/block) and
[microwave](results/franka_selection/open_microwave) directories contain
every candidate score, selections, overlap counts, group means and
paired intervals.

## Matched experiment

We hold the generator fixed and change how we select from its successful
rollouts. This addresses one confound in the [previous five-generator
comparison](franka_nll.md), where low-NLL demonstrations and high-NLL
demonstrations came from different planners. It tests a **selection rule**.
Likelihood can still covary with grasp, timing, retries, or path geometry,
so this experiment cannot identify a causal effect of changing NLL alone.

The generator is the [intact Franka OCBench controller](franka_ablation.md)
on block placement and microwave opening. Each of 50 scenes per task
contributes its first 20 successful trajectories, with independent planner
randomness and fixed scene, starting pose, cameras and prompt. No pool is
shared with evaluation. We require the physical task outcome both in
the 50 Hz rollout and in a replay of its 15 Hz commands, including lift
and release for blocks. We reject collisions and joint limit violations.
As in the upstream comparison, an isolated tracking flag does not veto
physical success. We record the stricter acceptance measure separately.

We use the same [teacher-forced FAST payload loss](franka_nll.md) on
the exact JPEG images, proprioception and target commands that training
will see. Every third control tick is an observation time. We average
nats per FAST token within each 10-step chunk and then average across
starts per trajectory. This gives each demonstration equal weight.
The model is untuned π₀-FAST-DROID throughout selection.

### Selection rules

Each policy sees just one of the 20 candidates for every scene.

| Rule | Which candidate enters training |
| --- | --- |
| Low NLL | Lowest NLL |
| Median NLL | Rank 10 or 11 by seeded fair coin |
| High NLL | Highest NLL |
| Random | Uniform draw, independent of score |
| DATAFARM D² | Lowest average motion distance over 12 [matched segments](franka_style.md) |
| Robust + low | Lowest NLL among the five best perturbation scores |

The DATAFARM condition reranks the OCBench pool with the learned motion
model. The posture score is recorded separately. All controls draw from
the same pool and may select the same candidate. Forcing disjointness
would bias the controls. We report overlaps explicitly.

The generator varies grasp orientation, approach offsets, intermediate
poses and timing **before** physics rollout using its usual sampling
distribution. We never alter a saved target to raise or lower its NLL.
We verified that all 600 installed training files contain exactly the
nominal command arrays. The robustness screen perturbs copies in memory.
Corrupting the training actions to force high NLL could independently
degrade imitation by breaking the observation-to-command relationship.

As a post-selection diagnostic, we looked for the largest within-scene
gap among pairs with identical strict-pass flags and retry counts,
duration within half a second, noisy success within one trial out of
eight and mean FAST length within 0.5 tokens. All 50 scenes per task
had eligible pairs. Their mean maximum gaps were 0.483 nats/token for
[block](results/franka_selection/block/matched_pairs.csv) and 0.267
for [microwave](results/franka_selection/open_microwave/matched_pairs.csv).
These pairs quantify remaining variation. They were not used for the
six training conditions.

Each candidate gets eight additional 15 Hz open-loop replays with
independent zero-mean Gaussian noise of standard deviation 0.035 in each
normalized arm command before clipping. This corresponds to 0.007 rad
of target noise before clipping. Gripper commands are unchanged.
Candidates in one scene share the same eight noise sequences. We rank
by success count, breaking ties randomly before examining likelihood.
The noise level was chosen in a small simulation pilot before likelihood
scoring. This screen tests sensitivity to execution errors. The success
rate used for selection is optimistic for the robust group.

### Separation checks

Before fitting, we require at least 0.25 nats/token mean difference
from low to high and at least 0.10 on each side of the median. For
each contrast the lower bound of a paired 95% interval must exceed
zero. At least 48 of 50 scenes must order the two extremes correctly,
and a randomly drawn high-group demonstration must exceed a random
low-group one in at least 90% of all 2,500 pairings. We repeat these
checks after dropping chunks padded beyond the final command, keeping
the original selection fixed. The checks apply to the three NLL groups.
Random, motion and robustness controls have no target likelihood.
These are design checks on the selected sets, not tests of generalization.

### Policy outcomes

We use the previous single-task rank-64 LoRA recipe, with seeds 42
and 43, batch size eight, 150-step linear warmup, then constant LR
of 0.00001. We evaluate steps 750 and 3,000 on 100 matched trials each
of the training task, brick placement and tall-block placement. The two
bowl tasks contribute equally to pooled placement. The reference is
the [untuned policy](franka_original.md). Success uses the completed
physical outcome over all trials, including previously unsuccessful
scenes. A decode failure after success preserves that success.

Primary comparisons are low minus high at step 3,000 for training-task
and pooled held-out success. For each comparison we average the two
training seeds within scene and bootstrap 10,000 paired scene samples
stratified by task and camera. Intervals describe variation over test
scenes conditional on these fits. We include seed-specific differences.
We also report the midpoint, random and other selection rules to help
interpret the direction of any change.

## Reproduction

Use an isolated π₀-FAST-DROID root on Della as in the
[upstream comparison](franka_original.md), with the current examples,
physics assets, checkpoint caches and blank output directories. Set
`REMOTE` locally to the SSH host and path of that root. The scripts
below use `python` from the relevant environment.

On Della, launch the CPU and GPU arrays.

```bash
bash examples/franka_fast/selection_submit.sh
```

Once candidate generation, rendering, perturbation tests and likelihood
jobs finish, sync the small traces and score them locally using the
converted DATAFARM checkpoints.

```bash
rsync -at --exclude='rgb-*' "$REMOTE/work/candidates/" work/candidates/
export PYTHONPATH=examples:examples/franka_fast:src
for t in block open_microwave; do
  python examples/franka_fast/selection.py score "$t" || exit 1
  python examples/franka_fast/selection_plot.py "$t"
  rsync -atR "docs/results/franka_selection/$t/selected.csv" "$REMOTE/"
done
```

Running `select` in place of `score` reuses the committed candidate scores.
On Della, materialize the selection by linking to the exact scored files
and submit training and dependent evaluation jobs.

```bash
source examples/franka_fast/runtime.sh
for t in block open_microwave; do
  "$PY" examples/franka_fast/selection.py install "$t"
  bash examples/franka_fast/selection_fit.sh "$t" | tee "$t.job"
done
```

To start evaluation before the final training step, run
`bash examples/franka_fast/selection_release.sh` from that same root.
It only releases a pending 750-step array when all six checkpoints
for its task and seed have been written. It leaves each 3,000-step
array dependent on training completion.

Sync manifests and results locally. The report checks the original
training and evaluation settings and requires complete trial sets.
Use `--partial` while jobs are still running. It writes preliminary
results under `work/selection/partial`.

```bash
mkdir -p work/selection
rsync -at --include='*/' --include='results.json' --include='complete' \
  --include='manifest.json' --exclude='*' "$REMOTE/runs" "$REMOTE/retention" \
  "$REMOTE/rgb" work/selection/
for t in block open_microwave; do
  python examples/franka_fast/selection_report.py "$t"
done
```

To regenerate the figures and tables from the committed trial outcomes,
run `python examples/franka_fast/selection_report.py "$t" --from-trials`
for each task with the same `PYTHONPATH`.
