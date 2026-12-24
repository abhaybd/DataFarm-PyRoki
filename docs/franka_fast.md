# Full π₀-FAST fine-tuning on Franka demonstrations

> **Historical results.** These measurements used the modified retimer.
> See the [faithful DATAFARM rerun](franka_faithful.md) for the current implementation.
> For exact reproduction use the [archived checkout](franka_timing.md#recovering-the-modified-retimer).
> The archived DATAFARM and raw TAMP trials used 20 waypoints per leg at 0.10 s.
> Both now plan with 32 waypoints at 0.15 s. DATAFARM uses the [JAX TiPToP port](retiming.md).
> Raw TAMP now uses [joint-limit timing](integration.md#sampling-and-validating-a-complete-plan).
> See [differences from upstream](integration.md#differences-from-upstream)
> for the current planner and retimer settings.
> Generate fresh trials under `work/franka-tiptop` and render training data
> under `work/fast-v4` to keep the datasets separate.
>
> The policy evaluation window remains 30 s before settling. Demonstrations
> retain their natural durations, including the return home and gripper dwells.

The [grid](../examples/franka_fast/study.py) crosses three demonstration
generators, four nested budgets and six training settings. We run the full grid twice with [OpenPI](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479)
`pi0_fast_base` and `pi0_fast_droid` as independent initializations.
This gives 144 models and 4,800 closed-loop trials. We update all 2,923,335,408 parameters including
the visual encoder. One training seed per cell limits the conclusions
we can draw about small differences.

| Demonstrations per task | Per single-task model | Per multitask model | Models per initialization |
| ---: | ---: | ---: | ---: |
| 10 | 10 | 50 | 18 |
| 25 | 25 | 125 | 18 |
| 50 | 50 | 250 | 18 |
| 100 | 100 | 500 | 18 |

For each generator (OCBench-style, DATAFARM and raw TAMP), each single-task
model learns one of block placement, brick into bowl, top drawer opening,
microwave opening and mug hanging. Each multitask model learns all five
from one generator. We select the first 100 [accepted episodes](franka_benchmark.md)
in seed order per generator and task. Smaller budgets take prefixes. This
matches successful demonstration counts across generators. The training
seeds can differ across generators due to rejection. All policies are
evaluated on the same fresh seeds 10000–10019.

## Results

**DATAFARM showed the clearest advantage on human action prediction at
larger budgets.** With DROID initialization and 100 demos per task, the five
single-task DATAFARM models averaged 3.218 nats per target token on related
human episodes. The untuned checkpoint scored 3.335. The paired difference
was −0.117 with a 95% bootstrap interval of −0.159 to −0.076. The largest
improvements were for mug hanging and block placement. The changes for
opening the drawer and microwave were less than 0.005 nats each.
On the separate DROID Toys probe the mean loss fell by 0.187 nats.

This was the **only** combination of generator, budget and training setting
that beat the untuned DROID checkpoint on the five-task average. Raw TAMP
had the lowest DROID-initialized loss at 10 and 25 demos in both training
settings. DATAFARM led at 50 and 100. The multitask DATAFARM model with 100
demos per task scored 3.552, still 0.217 above untuned DROID.
Both untuned checkpoints scored 0/100 in simulation. The original base model
exhausted its FAST retries on every trial, while the original DROID model
decoded actions but missed every goal.

![Success and human action loss by budget with DROID initialization](results/franka_fast/droid_overview.png)

**Simulation success depended on the task.** At 100 demos per task, the best
multitask result was 73/100 for OCBench-style data. The difference from
DATAFARM was 7 percentage points, with a paired interval of −5 to +19 points.
For single-task models, DATAFARM passed the most mug trials and OCBench
passed the most drawer trials. The following counts use DROID initialization
and 100 demos per task. Each task has 20 trials.

| Task | Single OCBench | Single DATAFARM | Single TAMP | Multi OCBench | Multi DATAFARM | Multi TAMP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Block on disc | 17 | 19 | 17 | 19 | 18 | 18 |
| Brick in bowl | 17 | 19 | 17 | 20 | 18 | 19 |
| Open drawer | 10 | 5 | 4 | 10 | 7 | 1 |
| Open microwave | 15 | 12 | 13 | 15 | 14 | 13 |
| Hang mug | 10 | 15 | 4 | 9 | 9 | 8 |
| **Pooled** | **69%** | **70%** | **55%** | **73%** | **66%** | **59%** |
| Human loss | 3.611 | 3.218 | 3.689 | 4.010 | 3.552 | 4.190 |

**Initialization mattered most for DATAFARM in simulation.** Across the four
budgets and two training settings, switching to DROID added 13.1 percentage
points for DATAFARM, 6.6 for raw TAMP and 2.8 for OCBench. DROID improved
the five-task human loss for every matched condition. Each row below pools
800 rollouts. All rows reuse the same 100 evaluation scenes.

| Initialization | Generator | Success | Human loss |
| --- | --- | ---: | ---: |
| Base | OCBench-style | 321/800 (40.1%) | 8.135 |
| Base | DATAFARM | 247/800 (30.9%) | 7.543 |
| Base | Raw TAMP | 296/800 (37.0%) | 8.622 |
| DROID | OCBench-style | 343/800 (42.9%) | 4.773 |
| DROID | DATAFARM | 352/800 (44.0%) | 4.298 |
| DROID | Raw TAMP | 349/800 (43.6%) | 4.414 |

![Success and human action loss by budget with base initialization](results/franka_fast/base_overview.png)

**Decoding remained a major failure mode at small budgets.** Across the
fine-tuned models, resampling recovered 3,411 of 4,948 malformed chunks.
Of the 1,908 successful trials, 618 required at least one resample.
Exhausted retries ended 627/1,200 trials at 10 demos and 114/1,200 at 100.
The final trial records include all such failures.

The [line plots](results/franka_fast/franka-fast-comparison.pdf) include
each task separately, initialization differences, decoding and DROID Toys.
The CSVs contain [base per-task](results/franka_fast/base_policy.csv),
[base pooled](results/franka_fast/base_pooled.csv),
[DROID per-task](results/franka_fast/droid_policy.csv),
[DROID pooled](results/franka_fast/droid_pooled.csv) and
[paired differences with intervals](results/franka_fast/paired.csv).
Pointwise 95% confidence intervals for the curves are available for
[base](results/franka_fast/base_intervals.csv) and
[DROID](results/franka_fast/droid_intervals.csv). Rates are fractions in
these files. The initialization differences use paired intervals.
Each pooled point averages the five tasks equally. The 97 human episodes
cover related instructions with different scenes and cameras. Lower loss
means better prediction of those recorded actions. Real-world performance
and human judgments of motion quality remain unmeasured.

## What the DATAFARM comparison measures

The [Franka planner](../examples/_franka_planning.py) uses the frozen converted
[DROID posture GMM](selection.md) and [motion encoder](model.md). The GMM
ranks feasible IK branches. The encoder contributes a differentiable
Mahalanobis cost during leg optimization and scores timing candidates.
Several choices distinguish this PyRoki implementation from the
[released toys-on-plate example](https://github.com/SamratSahoo/DATAFARM/blob/fd403ea6eb16163261a13439fe9bbc10a980f50d/data_collection/configs/place_toys_on_plate.yaml).

- **Planning.** We supply simulator object poses and scripted task sequences.
  In these runs DATAFARM and raw TAMP shared the same PyRoki IK solver, 24 starting poses,
  geometric constraints, gripper dwells and 20-waypoint leg solver.
  DATAFARM selects the best feasible GMM score and uses an encoder weight
  of 0.3. Raw TAMP selects the nearest feasible solution and uses weight
  zero. The upstream example uses perception, cuTAMP and cuRobo with 12
  posture seeds and an encoder weight of 25,000. The optimizers scale
  their objectives differently, so the weights aren't directly comparable.
- **Timing.** Both PyRoki methods interpolated joint paths. Raw TAMP used
  the fixed clock in these runs. The original experiment used [modified retiming](franka_timing.md#recovering-the-modified-retimer) with a quintic
  clock and explicit penalties for profile variation, deviations from
  uniform timing, duration, acceleration and jerk. We use zero boundary
  speed and zero additional path smoothing. The upstream example specifies
  0.07 and 0.0003 respectively. To limit CPU cost we use 16 knots, three
  starts and 50 iterations per segment. The saved settings were identical
  across all 1,500 retimed segments in the training set.
- **Training.** The [upstream policy recipe](https://github.com/SamratSahoo/DATAFARM/blob/fd403ea6eb16163261a13439fe9bbc10a980f50d/vla/configs/place_toys_on_plate.yaml)
  uses π₀.₅-DROID, non-idle filtering and a 50/50 mix with human DROID
  data. All three generators here use the same π₀-FAST schedule and only
  simulated demonstrations for fine-tuning. We retain full trajectories.

Across 500 accepted episodes per generator, mean recorded durations including
settling were 21.77 s for DATAFARM, 15.40 s for raw TAMP and 15.26 s for
OCBench. Matching episode counts and training updates leaves more distinct
observation times available in longer demonstrations. The comparisons
measure the combined effects of posture choice, trajectory optimization
and timing. They cannot isolate the contribution of the learned encoder.

## Training and observations

The simulator produces 50 Hz traces. We sample measured positions on the
nearest simulation ticks at 15 Hz and divide joint displacement by the actual
time interval. Each target contains 10 steps of seven joint velocities and
the absolute gripper command. The state contains seven angles and the
mean of the two gripper driver angles divided by 0.8. Each training input
uses the task instruction and two 224×224 RGB images, one fixed view and
one attached to the hand. We render a possible starting observation every
third action. Windows ending past the trace repeat the last action.
We use the base model's DROID quantiles for normalization and the
[FAST tokenizer](https://huggingface.co/physical-intelligence/fast/tree/ec4d7aa71691cac0b8bed6942be45684db2110f4)
for action labels.

The sampler draws a task, episode and observation uniformly in sequence.
Training uses OpenPI's image augmentations and masked autoregressive loss,
batch size 8, seed 42, AdamW (β₁ 0.9, β₂ 0.95, weight decay 1e-10), gradient
norm clipping at 1 and 150 warmup steps to 1e-5 followed by cosine decay
to 1e-6. We use 3,000 steps for single-task models and 15,000 for multitask
models to keep expected draws per task fixed. This varies the number of
passes over the demonstrations with budget. Training uses float32 master
weights and bfloat16 first moments. Each run saves a standalone bfloat16
parameter tree and scores that snapshot.

## Evaluation

- **Human action prediction.** We select 97 related episodes by instruction
  from DROID 1.0.1, with 17 for hanging and 20 for each other task.
  Categories include variations such as block stacking and hanging measuring
  cups. A separate probe uses 31 picking and bowl episodes from
  [DROID Toys](https://huggingface.co/datasets/shrg7/droid-toys).
  We score 16 evenly spaced windows per episode with the original human
  prompt before and after fine-tuning. The metric is mean teacher-forced
  negative log likelihood per masked token in nats, averaged over windows
  and episodes. Lower is better. Negative changes indicate improvements
  over the corresponding untuned checkpoint. The human arm targets use the
  same measured-velocity convention at 15 Hz. We exclude these episodes
  from fine-tuning. Overlap with either checkpoint's previous training
  is unknown. Task and camera differences limit comparisons with simulation.
- **Closed-loop success.** A policy receives only images, proprioception
  and text. It executes nine actions (0.6 s) per prediction for 30 s,
  integrating bounded velocities into position commands at 50 Hz. The
  [physical outcome and motion checks](franka_benchmark.md#success-criteria)
  are applied after settling. A separate goal rate ignores motion checks.
  We score 20 trials per task per policy, or 2,400 trials per initialization.
- **Decoding.** The initial decode is greedy. A malformed FAST action payload
  gets up to three independent stochastic resamples at temperature 0.4 on the
  same observation. Only pending predictions are resampled. Physics stays
  paused. Four unsuccessful draws end the trial as a failure. Results record
  the number of retried chunks, resamples, recoveries and exhausted trials.

## Reproduction on Della

Della uses two isolated result directories,
`/scratch/gpfs/SHAHD/ad4217/franka-fast` and its sibling `franka-fast-droid`.
The default initialization is `pi0_fast_base`. In the second directory,
write `pi0_fast_droid` to `initialization.txt` before submitting any jobs.
Use the same data and cached weights in both roots. We keep the DROID
quantiles distributed with the base model for both initializations, so
each demonstration has identical tokens across comparisons. The action
bounds distributed with the DROID checkpoint differ slightly. Both use
two actual views, omitting the blank exterior image in the default
OpenPI DROID adapter.
Keep the generation and training environments separate. The JAX version
used by the planners differs from the OpenPI training environment.

1. Use the [generation environment](franka_benchmark.md#reproduce-the-comparison)
   to run the following from the checkout. The larger attempt cap allows
   generators to continue past rejected demonstrations.

   ```sh
   python examples/franka_benchmark.py demos --trials 100 --max-attempts 350 \
     --tasks block bowl open_drawer open_microwave mug
   ```

2. Stage `examples/`, `work/assets/`, and the five task directories from
   `work/franka-tiptop/` at the experiment root. The [runtime](../examples/franka_fast/runtime.sh)
   defaults to the existing Della OpenPI environment at
   `../pi0-molmobot/bootstrap/.venv/bin/python` (Python 3.11, OpenPI
   215abfb2, JAX 0.5.3, Flax 0.10.2, Optax 0.2.4, Orbax 0.11.13).
   Override `PY` to select another compatible installation. The DROID
   datasets are under `../../shared/datasets/`. The Toys cache has
   contiguous uint8 HWC frames in dataset index order for the two cameras.
   Keep downloaded weights and human data outside Git.

   ```sh
   mkdir -p logs cache
   source examples/franka_fast/runtime.sh
   uv pip install --target cache/physics --no-deps --python "$PY" mujoco==3.17.0
   "$PY" examples/franka_fast/download.py --droid-probe
   export OPENPI_DATA_HOME=$PWD/cache/openpi
   sbatch --array=0-14 examples/franka_fast/render.sh 0 100
   ```

3. Run the DROID scan and extraction on a CPU compute node. Use an empty
   output folder for a new selection. Wait for the render array before
   training. For a quick GPU test, use
   `sbatch --time=00:45:00 examples/franka_fast/train.sh --smoke`.

   ```sh
   "$PY" examples/franka_fast/droid.py scan --stop 2048
   "$PY" examples/franka_fast/droid.py extract
   bash examples/franka_fast/sweep.sh train
   ```

4. After preparing the human probe, submit the base reference and pair each
   training array with an evaluation array using the same index list.
   Slurm releases each evaluation when its corresponding model succeeds.
   The report checks for every expected evaluation before pooling.

   ```sh
   sbatch examples/franka_fast/evaluate.sh --base
   bash examples/franka_fast/sweep.sh eval "$training_job" "$indices"
   "$PY" examples/franka_fast/report.py
   ```

The optional diagnostic uses `download.py --droid-probe` and
`diagnose.py` on a GPU node. It decodes training labels and compares the
two original checkpoints on identical observations. It does not change
the training initialization. All 480 synthetic targets in this test decoded.
On eight block observations the original base weights produced eight
wrong-length outputs. The original DROID weights produced eight valid ones.
Adding a blank second exterior image gave the same valid counts. These
counts measure format compatibility before fine-tuning.

### Rerun one generator

For a new DATAFARM run, use fresh sibling experiment directories with
the second named `<base>-droid`. Prepare the two initializations and assets
as above. Share the same `work/fast-v4` directory across the two roots and
use the original untuned rollouts for each initialization. Stage the new
traces under `work/franka-tiptop` in the base directory. To collect only
DATAFARM, add `--methods datafarm` to the demonstration command.

From the base directory, run `bash examples/franka_fast/rerun.sh datafarm 10`.
Repeat for 25, 50 and 100 once the preceding budget has rendered and
the next set of accepted demonstrations is available. The script renders
only the additional episodes, submits the single-task and multitask
fine-tunes for both initializations, and schedules each evaluator after its
corresponding training job succeeds. Keep the same seed order when adding
episodes. For interim scores in an isolated experiment directory, use
`report.py --partial`. A complete three-method report also needs the
other two generators' run manifests, scores and rollouts.

Each policy has a directory `runs/<method>-<task or all>-<budget>/` with
the exact training seed manifest, loss log, model parameters and human
probe scores. Simulated trials and task-related human scores live under
`rollouts/`. The report writes `policy.csv` and `pooled.csv`. Use
`--partial` for an interim report. Missing trials never count as failures.

## Paired comparisons, figures and evaluation videos

Copy the Della `rollouts/` and `runs/` directories (excluding `params/`) from each experiment
into `work/policies/` and `work/policies-droid/` respectively. Include
`initialization.txt` for DROID. The [paired comparison](../examples/franka_fast/paired.py)
regenerates the reports, checks training splits and writes `paired.csv`.
Each difference is A minus B. Success differences use fractions and loss
differences use nats per token. The 95% percentile intervals use 10,000
paired bootstrap draws. We resample simulation seeds or human episodes
within each task and weight tasks equally. For the overall comparison we
average each seed or episode across budgets and training settings before
resampling. These intervals describe evaluation sampling for the fitted
models. They do not cover training randomness or task selection.

The script also writes `intervals.csv` in each experiment directory.
Individual task success rates use 95% Wilson score intervals, including
when all 20 trials pass or fail. For pooled rates, resample counts and
human losses we use 10,000 percentile bootstrap draws within tasks.
Each human episode contributes one mean over its 16 windows. On the shared
Toys probe we average across single-task models for each episode before
resampling the 31 episodes. All intervals are pointwise.

Install Matplotlib into the local
plotting environment. The [figure script](../examples/franka_fast/figures.py)
renders line plots as separate PDFs and PNGs, plus one combined
`figures/franka-fast-comparison.pdf` with the two initializations on consecutive pages. Each task
has a page comparing single-task and multitask training across budgets. The
[replay script](../examples/franka_fast/videos.py) needs the same assets and
simulation environment as demonstration generation. It renders all three
learned policies against one shared clock. The default seed is 10000, the
first evaluation scene. Each panel lists the full 20-trial result and the
outcome of the selected trial. A stopped episode holds its last state.

```sh
python examples/franka_fast/paired.py
python examples/franka_fast/figures.py --droid work/policies-droid
for scope in single all
do
  for budget in 10 25 50 100
  do
    PYTHONPATH=examples MUJOCO_GL=egl python examples/franka_fast/videos.py \
      --scope "$scope" --budget "$budget" --speed 4
  done
done
```

The comparison figure plots DROID minus base. Positive success differences
and negative loss differences favor DROID. Use `--root work/policies-droid`
with `videos.py` for the second set of replays.
