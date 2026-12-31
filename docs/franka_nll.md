# Does frozen π₀-FAST-DROID action likelihood predict LoRA transfer?

**Lower per-token NLL ranked held-out performance better than either
DATAFARM score after 3,000 updates. It did poorly at predicting how well
the new task was learned.** At 750 updates the pattern reversed. These are
retrospective comparisons, with just five generators and one common
training seed.

The [short LoRA replay](franka_virtual.md) tests whether initial gradient
alignment and changes in human action loss do better.

In a [follow-up with the same generator and scenes](franka_selection.md),
selecting the lowest-NLL demonstration per scene **hurt held-out placement**
relative to selecting the highest. The difference was 22 percentage points
after block training and 13.25 after microwave training. The earlier ranking
across five generators did not generalize to selecting individual trajectories.

![Action NLL, microwave success and held-out placement with 95% intervals](results/franka_nll/comparison.png)

## Microwave opening

| Generator | Nats/token (95% CI) ↓ | Microwave at 3,000 | Placement at 3,000 |
| --- | ---: | ---: | ---: |
| Untuned | — | 14% | 68% |
| Raw TAMP | 5.312 (5.282–5.345) | 65% | 74% |
| OCBench | 5.500 (5.467–5.533) | 97% | 74.5% |
| JAX port | 5.675 (5.639–5.713) | 56% | 72.5% |
| Upstream pose | 5.733 (5.683–5.782) | 77% | 68% |
| Upstream joint | 5.798 (5.751–5.847) | 75% | 69% |

### How the metrics ranked the policies

The table reports Spearman ρ for each outcome. A positive value means
lower cost predicted higher success. The last column considers the five
pairs out of ten where one policy scored strictly higher on both outcomes
at 3,000 steps. It counts how often the offline score picked that policy.

| Offline cost | Microwave at 750 | Placement at 750 | Microwave at 3,000 | Placement at 3,000 | Both at 3,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FAST NLL per action token | +0.60 | −0.36 | −0.10 | +0.80 | 4/5 |
| FAST NLL per chunk | −0.30 | −0.97 | −0.80 | −0.10 | 1/5 |
| OpenPI suffix loss | −0.10 | −0.82 | −0.60 | +0.20 | 2/5 |
| DATAFARM motion D² | −0.60 | +0.36 | +0.10 | −0.80 | 1/5 |
| DATAFARM posture NLL | −0.70 | −0.36 | −0.70 | −0.60 | 0/5 |

The most consequential miss is **raw TAMP versus OCBench**. The frozen
policy found TAMP more predictable. OCBench learned microwave opening
better at both checkpoints. Its 3,000-step advantage was 32 percentage
points (paired 95% CI +22 to +42) on microwave and 0.5 points (−8 to +9)
on held-out placement. All five policies finished at or above untuned
pooled placement (68%). This limits what we can infer about forgetting.

The strongest positive association at 3,000 steps, ρ = +0.80, has an
exact two-sided permutation p of 0.13. Resampling the evaluation scenes
gave a 95% interval of −0.21 to +1.00. The advantage over motion D² was
+1.60 in ρ (−0.41 to +2.00), and over posture it was +1.40 (−0.60 to
+1.70). Neither gap reliably separates the metrics. On the three
DATAFARM variants with two seeds, lower action NLL correctly ordered
both seed-averaged outcomes at 3,000 steps, from JAX to upstream pose
to upstream joint. The microwave ordering changed between seeds.

**Normalization mattered.** Raw TAMP used 9.5 FAST tokens per chunk
and OCBench used 14.3. Summed NLL ranked the five datasets exactly as
token count alone did. It put OCBench last. Dropping padded chunks at
the end of each demo preserved the per-token ordering.
So did matching scene seeds and camera assignments. Substituting the
earlier JAX run changed its microwave result from 56% to 78% with
essentially unchanged per-token NLL. The five-way correlations then
became 0.00 for microwave and +0.80 for placement.

## Block placement

Block provides the clearest counterexample to using per-token NLL to
screen out datasets that induce forgetting. Both seeds learned more
from upstream cuTAMP and lost more on the held-out tasks. The table
averages both seeds at 3,000 steps.

| Generator | Nats/token (95% CI) ↓ | Block | Held-out placement | Change from untuned |
| --- | ---: | ---: | ---: | ---: |
| Untuned | — | 5% | 68% | — |
| Upstream cuTAMP | 6.214 (6.157–6.274) | 51.5% | 46% | −22 pp |
| JAX port | 6.315 (6.279–6.353) | 33% | 83.75% | +15.75 pp |

The paired difference in NLL was −0.101 nats/token for cuTAMP minus
JAX (95% CI −0.167 to −0.030). DATAFARM motion D² also favored cuTAMP
on average. The posture prior favored JAX. These two generators trade
off the outcomes, so neither counts as a win on both. See the
[paired policy results](franka_original.md#block-placement) for uncertainty
in the success rates.

## How the scores were computed

We scored 40,544 windows across eight 50-demo training sets, including
the earlier JAX microwave run. Some demonstrations recur across sets.
The frozen model sees the same inputs and targets used for adaptation. Each
training example includes a ZED exterior view, an unmasked black second view,
a wrist view, the task prompt and the measured robot state. The target is a
ten-step chunk of the actual 15 Hz commands, including gripper commands. The
scorer visits every saved start time, spaced three control steps apart. It
uses the teacher-forced probabilities of the observed tokens, with no action
sampling, image augmentation or parameter updates.

For a chunk with FAST action codes $z_1,\ldots,z_K$, the primary metric is

$$
-\frac{1}{K}\sum_{i=1}^K\log p_{\theta_0}(z_i\mid
    \mathrm{images},q,\mathrm{prompt},\text{Action prefix},z_{<i}).
$$

We average over observation times within a demo and then equally across the
50 demos in its training set. That matches the training sampler. Units are
nats per FAST code. This measures predictability of the tokenized commands,
and depends on how FAST compresses them. The first batch of each job checks
both the action-only and full suffix reductions against OpenPI's
`compute_loss` with the corresponding masks.

[Per-demo scores](results/franka_nll/episodes.csv) and
[dataset means and evaluation outcomes](results/franka_nll/results.csv)
include the following alternatives.

- `chunk` sums the losses on the FAST codes. `sequence` also includes the
  delimiter and end token. `training_loss` is OpenPI's mean over the entire
  target suffix, including the action prefix.
- `unpad_token` and `unpad_chunk` exclude chunks that repeat the last action
  beyond the demonstration horizon. `tokens` counts FAST codes per chunk.
- `motion` and `posture` use the [DATAFARM scoring procedure](franka_style.md)
  on those same 50 training episodes. Both come from measured trajectories.

## Comparisons

We use the [original planner comparison](franka_original.md) for JAX and
upstream DATAFARM and the [regularization study](franka_regularization.md)
for OCBench and raw TAMP. These are single-task LoRA-64 fits with the same
training settings. Each checkpoint has 100 evaluations per task. Pooled
placement equally weights brick and tall-block placement into a bowl.
Untuned success was 14% on microwave, 5% on block and 68% on pooled
placement. Every evaluation scene contributes, including previous failures.
Within a task, ranking final success gives the same ordering as ranking
change from the untuned baseline.

The five-way analysis uses microwave training seed 42. This is the only
seed with all five generators. We report 3,000 updates as the primary
checkpoint and 750 as an earlier comparison. Seed 43 is available for
the JAX and two upstream fits. Block has two generators, so we report
their outcomes separately. We exclude the heuristic ablations.

The [association table](results/franka_nll/associations.csv) uses Spearman
correlations with **negative** cost so positive values support the proposed
ordering. Exact two-sided permutation values enumerate all 120 assignments
of the five metric ranks. These are descriptive comparisons of five fixed
generators. No multiple-testing correction is applied. `better_both` counts
pairs with a strict winner on both learning and held-out success.
`correct` counts those where that winner also has lower cost. The pairs
share generators and are dependent.

The primary rows use `scope=all` and `jax_set=original`. Alternative rows
substitute the earlier JAX dataset and fit (`constant`), or compute all
offline scores on 46 shared training scenes (`shared`) or the 42 with the
same camera assignment (`same_rig`). The corresponding policies always
trained on their full 50 demonstrations. Intervals on offline scores use
10,000 bootstrap resamples of whole demos. Policy success intervals use
Wilson bounds. Neither measures variation from retraining the policy.
The [correlation intervals](results/franka_nll/evaluation_intervals.csv)
hold the datasets and trained policies fixed. We resample 100 evaluation
scenes with replacement within each task 10,000 times, keeping each
scene paired across policies and metrics. These intervals only quantify
variation from evaluation scenes. The OCBench versus TAMP differences
use the same pairing and the percentile bootstrap in `paired.py`.

## Reproduction

To recompute the comparisons and plot from the committed per-demo scores,
run the following from the repository root.

```bash
export PYTHONPATH=examples:examples/franka_fast:src
python examples/franka_fast/action_nll_report.py --from-episodes docs/results/franka_nll/episodes.csv
python examples/franka_fast/action_nll_plot.py
```

Run the [scorer](../examples/franka_fast/action_nll.py) from the Della
experiment root used for the upstream study, with the sibling regularization
root available. The array uses eight single-GPU jobs. Once the files have
been synced locally, the report also needs the saved trajectories from
the two studies and the frozen DATAFARM checkpoints.

```bash
# Della
sbatch examples/franka_fast/action_nll.sh
# Local repository
rsync -at "$REMOTE/action-nll/" work/original/action-nll/
export PYTHONPATH=examples:examples/franka_fast:src
python examples/franka_fast/action_nll_report.py
python examples/franka_fast/action_nll_plot.py
```
