# Can short LoRA updates predict learning and forgetting?

**The gradient projection tracked early human loss closely. That loss
was a poor predictor of later policy success.** The combined ranking
of synthetic and human loss improvements picked the wrong generator
in all five microwave comparisons with a clear winner on both observed
outcomes at 3,000 steps. Initial gradient norm was more useful here,
although the block comparison shows why it needs further testing.

## Microwave opening

![Early loss reductions versus later microwave and placement success](results/franka_virtual/comparison.png)

The table shows **reductions** in nats per token after 50 updates, so
larger numbers mean a better fit. The cosine is between the synthetic
and Toys gradients before training. Success rates are for step 3,000.

| Generator | Cosine | Synthetic reduction | Toys reduction | Microwave | Placement |
| --- | ---: | ---: | ---: | ---: | ---: |
| OCBench | 0.578 | 0.1282 | 0.0160 | 97% | 74.5% |
| Raw TAMP | 0.599 | 0.1454 | 0.0160 | 65% | 74% |
| JAX port | 0.670 | 0.1313 | 0.0184 | 56% | 72.5% |
| Upstream pose | 0.698 | 0.1171 | 0.0182 | 77% | 68% |
| Upstream joint | 0.713 | 0.1027 | 0.0183 | 75% | 69% |

The JAX port led the combined ranking. OCBench came last, even though
it had the highest observed success on both outcomes. JAX improved Toys
loss by 0.00245 nats more than OCBench (paired 95% CI 0.00158 to 0.00330).
The broader DROID set gave the same ordering across the five methods.
Toys improvements for OCBench and raw TAMP differed by only about
0.00002 nats, so a rank difference can reflect a very small effect.

### Which scores agreed with success?

Each entry is a Spearman correlation, oriented so positive values favor
the hypothesis. The final column counts correct choices among the five
pairs at 3,000 steps where one policy had strictly higher observed
success on both outcomes.

| Predictor | Microwave at 750 | Placement at 750 | Microwave at 3,000 | Placement at 3,000 | Both at 3,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lower frozen action NLL | +0.60 | −0.36 | −0.10 | +0.80 | 4/5 |
| Lower initial synthetic gradient norm | +0.40 | +0.82 | +0.50 | +0.30 | 4/5 |
| Higher gradient cosine with Toys | −0.70 | −0.05 | −0.20 | −0.90 | 0/5 |
| Smaller adapter displacement | −0.10 | +0.56 | +0.60 | −0.50 | 3/5 |
| Larger first-order Toys improvement | −0.60 | +0.05 | −0.40 | −0.50 | 1/5 |
| Larger synthetic improvement | +0.30 | −0.67 | −0.50 | +0.60 | 3/5 |
| Larger Toys improvement | −0.70 | −0.36 | −0.70 | −0.60 | 0/5 |
| Combined improvement ranks | −0.41 | −0.90 | −0.97 | −0.15 | 0/5 |

Lower gradient norm also picked all five joint winners at 750 steps.
The five microwave generators share just one training seed. All five
policies reached or exceeded untuned placement success at 3,000 steps.
Their observed placement rates were separated by just 6.5 points.
These comparisons provide little evidence about the magnitude of actual
forgetting. We would need independent tasks and training seeds to
validate a rule for choosing datasets.

The combined ranking was sensitive to the prefix length. With 10 steps
it picked 3 of 5 joint winners at 3,000 steps. With 100 steps it picked
none, with one tie. Substituting the earlier JAX dataset and policy at
the primary 50-step prefix gave 2/6 for the combined score, 0/6 for
cosine and 6/6 for gradient norm. The short replays give no evidence
for preferring the combined score to frozen action NLL here.

For placement after 3,000 steps the evaluation-scene 95% intervals for
ρ were −1.00 to +0.21 for cosine, −0.90 to +0.50 for Toys improvement
and −0.67 to +0.82 for lower gradient norm. The contrast between the
methods is exploratory. An inverse correlation in this small sample
is insufficient reason to optimize for less alignment.

## Local prediction and transfer

![Measured loss reductions and linear forecasts over the first 100 updates](results/franka_virtual/prefixes.png)

All 13 replays had positively aligned synthetic and human gradients
at initialization. All improved Toys loss by step 50. The first-order
projection onto the **actual** parameter displacement had a mean
absolute error of 0.00026 nats per token at that point. This is a local
check of the linear approximation. Computing the displacement itself
requires the optimizer steps.

At 100 steps every replay still improved Toys loss, averaging 0.0809
nats of improvement. The mean absolute error of the projection grew to
0.0112 nats. The dashed curves use the measured displacements at each
step, so this gap measures departure from the local approximation even
when the actual parameter movements are known.

### Block placement

Block training gives a direct test of forgetting. The table averages
the two seeds. Loss reductions are at step 50, success at step 3,000.

| Generator | Gradient norm | Cosine | Synthetic reduction | Toys reduction | Block | Placement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| JAX port | 1.333 | 0.794 | 0.0829 | 0.0208 | 33% | 83.75% |
| Upstream cuTAMP | 1.150 | 0.763 | 0.0840 | 0.0188 | 51.5% | 46% |

In both seeds, the human loss improvement and gradient cosine favored
JAX. JAX gained 0.00203 nats more on Toys (paired 95% CI 0.00128 to
0.00280) and 0.00184 more on broader DROID (0.00129 to 0.00240).
This gets the relative ordering right. Yet cuTAMP improved human loss
while ultimately losing 22 percentage points on held-out placement.
Lower gradient norm would have favored cuTAMP. The synthetic loss
improvements switched order across seeds.

Two issues limit the interpretation. First, lowering average token loss
on human trajectories can coexist with poorer decisions in closed-loop
simulation. Second, 50 updates during warmup measure a much shorter
training horizon than the final checkpoint. These experiments cannot
separate the effect of the time horizon from the choice of human probe.

See the [per-run scores](results/franka_virtual/results.csv),
[paired loss differences](results/franka_virtual/paired.csv),
[rank comparisons](results/franka_virtual/associations.csv) and
[evaluation intervals](results/franka_virtual/intervals.csv).

## Experiment

Each replay starts with frozen π₀-FAST-DROID weights and fresh rank-64
adapters. It follows the first 100 updates of an existing fit using the
same random seed, dataset, batch order, image augmentation, optimizer
and schedule. The [replay](../examples/franka_fast/virtual_update.py)
shares the [training code](../examples/franka_fast/train.py). We discard
the adapted parameters. Only the synthetic data contributes to optimizer
updates. Human gradients are computed separately for analysis.

We measure the change in the OpenPI training objective in evaluation mode,
in nats per masked suffix token. We average over starts within each episode
and then equally over episodes. We evaluate the same examples before and
after 10, 50 and 100 updates. **50 is the primary comparison**. All three
are within the original 150-step learning rate warmup. A negative loss
change means better prediction. The plot reverses the sign to show gains.

- **Synthetic** uses eight evenly spaced starts from the unused starts
  of each of the 50 training demos. We exclude starts sampled by either
  training seed in the first 100 updates. Adjacent chunks can overlap.
  Including the final available start puts 11.75–12.5% of probe windows
  in the region with repeated final labels, more than uniform sampling.
  This tests fit to those demonstrations, with no claim of generalization
  to new scenes.
- **DROID Toys** uses all 31 human picking and bowl-placement episodes,
  with 16 starts per episode. This is the primary reference because the
  held-out simulation tasks are both placements into bowls.
- **Broader DROID** uses eight starts from each of the 97 human episodes
  in the [prior probe](franka_fast.md#evaluation), spanning blocks, bowls,
  drawer opening, microwave opening and hanging. We report the mean
  across episodes and the individual task means.

Both human probes use the same measured joint velocity and gripper
command convention as the simulation labels, with the real prompt and
camera images. All probes use the DROID normalization and three image
slots, including the black second exterior view. Overlap with original
pretraining is unknown. Human action loss is a proxy for performance.
The observed outcomes are success rates on closed-loop simulation trials.

## Comparisons

The [previous likelihood study](franka_nll.md) supplies the scores and
outcomes for these exact datasets. The [upstream comparison](franka_original.md)
and [regularization study](franka_regularization.md) supply the individual
rollouts. We compare microwave fits from five generators using their
common training seed 42. The current JAX set is primary and the earlier
JAX set is a sensitivity check. Both seeds are available for the three
DATAFARM microwave variants and for both block variants. We keep the
tasks separate. There are 100 evaluation trials per task and checkpoint.
Placement pools 100 brick and 100 tall-block trials. Untuned success is
14% for microwave, 5% for block and 68% for placement.

The optimizer clips gradients at norm 1 and uses AdamW. We compute the
following offline scores in the actual space of 111,476,736 adapter
parameters. Probe gradients use mean losses without augmentation.

- Gradient norm is the norm of the mean synthetic gradient before clipping.
  Displacement is the Euclidean distance from the initial adapters.
- Cosine compares the mean synthetic gradient with the mean human gradient
  at initialization. Higher values indicate more compatible descent directions.
- The first-order prediction is the initial human loss gradient dotted
  with the actual parameter displacement. A negative value predicts
  improved human loss. We compute it after the first minibatch as well as
  at each short checkpoint. The measured change includes nonlinear effects.
- The combined score averages the rank of the synthetic loss change and
  the rank of the Toys loss change, with equal weights and no regression.
  We use average ranks for ties.

The association table uses Spearman correlations oriented so positive
means agreement. It counts correct predictions for generator pairs with a
strict observed winner on both outcomes. Predicted ties are recorded
separately and receive no credit. Pairs share generators. Exact two-sided
permutation p-values enumerate the 120 assignments of five scores and
are unadjusted for multiple comparisons. Interval estimates on loss
changes use 10,000 paired bootstrap samples of whole episodes. Success
intervals use Wilson bounds. The correlation intervals resample evaluation
scenes within task, paired across policies, with the offline scores fixed.
None of these intervals measures variation across new training seeds.

## Reproduction

Submit the array from the original Della experiment root with the
sibling regularization and DROID data roots available. The prefix checks
compare the first three logged minibatch losses and steps 50 and 100
against the archived runs.
All 13 first losses matched exactly. Nine replays matched at all five
checkpoints. The maximum absolute difference across all checks was
0.00733 nats. The remaining replays are approximate reproductions.
The [raw files](results/franka_virtual/raw) include each comparison
and all per-episode losses.

```bash
sbatch examples/franka_fast/virtual_update.sh
```

The local report uses only the committed replay measurements and
previous trial records. Run from the repository root.

```bash
export PYTHONPATH=examples:examples/franka_fast:src
python examples/franka_fast/virtual_report.py
python examples/franka_fast/virtual_plot.py
```
