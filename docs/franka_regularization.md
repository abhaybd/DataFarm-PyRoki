# Preserving pick-and-place while learning microwave opening

We compare two ways to limit forgetting in π₀-FAST-DROID. Weight interpolation
uses an existing full fine-tune. Low-rank adaptation (LoRA) trains only new
parameters. Both experiments use the [same scenes, cameras and task
criteria](franka_filament.md#training-and-evaluation-protocol) as the
constant-rate full fine-tunes.

The [upstream DATAFARM study](franka_original.md) repeats the rank-64
comparison with two training seeds on microwave and block placement.

**For an existing OCBench checkpoint, start with the 50/50 mix.** It
reached 98% microwave success and 78.5% on the two held-out tasks with
no additional training. OCBench rank-64 LoRA at 3,000 steps reached 97%
and 74.5%. On paired scenes the mix led by 1 point on microwave opening
(95% CI −3 to +5) and 4 on placement (−3.5 to +11.5). The runs used
different training budgets and both intervals include zero.

The [trial records](results/franka_retention/regularization/trials.csv)
cover 8,100 new episodes and 3,000 control episodes. The
[summary](results/franka_retention/regularization/summary.csv) includes
per-task rates and changes relative to untuned DROID and the corresponding
full fine-tune. These measurements test simulated transfer to two
pick-and-place tasks. They cannot establish alignment with human behavior
more broadly.

For the effect of individual OCBench demonstration heuristics, see the
[rank-64 ablations](franka_ablation.md).

## Mixing untuned DROID with the 1,000-step checkpoint

**The 50/50 mix improved both observed rates for all three generators.**
OCBench opened the microwave on 98/100 scenes and placed 73/100 bricks
and 84/100 tall blocks. Against the original 1,000-step OCBench policy,
this was a 12-point gain in microwave success (paired 95% CI +5 to +20)
and a 7.5-point gain in pooled placement (−0.5 to +15.5). The interval
for the placement gain includes zero.

![Microwave and held-out placement success by mixing coefficient with 95% Wilson intervals](results/franka_retention/regularization/soup.png)

Each cell gives **microwave success / pooled placement success** in percent.
The coefficient is the fraction of fine-tuned weights.

| Fraction | OCBench | DATAFARM | Raw TAMP |
| ---: | ---: | ---: | ---: |
| 0 (untuned) | 14 / 68 | 14 / 68 | 14 / 68 |
| 0.25 | 16 / 67 | 10 / 67.5 | 8 / 71.5 |
| 0.50 | 98 / 78.5 | 48 / 79.5 | 40 / 73.5 |
| 0.75 | 94 / 76.5 | 62 / 67 | 19 / 63.5 |
| 1 (full) | 86 / 71 | 36 / 51.5 | 14 / 48.5 |

The 50/50 DATAFARM mix had the highest observed placement rate, one point
above the 50/50 OCBench mix, but opened 50 fewer microwaves. Increasing
DATAFARM's fine-tuned fraction to 0.75 raised microwave success to 62% and
reduced placement success to 67%. At 0.25 all three generators had
microwave rates close to untuned DROID.

## LoRA across training durations

**At 3,000 steps every LoRA run improved pooled placement over the
corresponding full fine-tune.** Gains ranged from 24.5 to 51.5 percentage
points. The result was different at step 750. For example, full OCBench
reached 80.5% placement then, and its three LoRA runs reached 61.5–68%.
At rank 4 none of the generators exceeded untuned microwave success at
step 750. The same runs reached 59–98% after 3,000 steps.

![LoRA microwave and pooled success by rank with 95% Wilson intervals](results/franka_retention/regularization/lora.png)

Each cell gives **microwave success / pooled placement success** in percent.
Full fine-tuning updates 2.92 billion parameters. Ranks 4, 16 and 64 update
6.97, 27.87 and 111.48 million parameters respectively.

| Updates | Training | OCBench | DATAFARM | Raw TAMP |
| ---: | --- | ---: | ---: | ---: |
| 750 | Rank 4 | 12 / 68 | 0 / 63 | 8 / 64.5 |
| 750 | Rank 16 | 86 / 61.5 | 5 / 60 | 15 / 62 |
| 750 | Rank 64 | 99 / 68 | 43 / 60 | 83 / 58 |
| 750 | Full | 87 / 80.5 | 19 / 60 | 28 / 50.5 |
| 3,000 | Rank 4 | 98 / 62.5 | 59 / 68.5 | 71 / 58.5 |
| 3,000 | Rank 16 | 100 / 58.5 | 90 / 72.5 | 69 / 67.5 |
| 3,000 | Rank 64 | 97 / 74.5 | 78 / 70 | 65 / 74 |
| 3,000 | Full | 72 / 34 | 62 / 28 | 48 / 22.5 |

For DATAFARM, rank 16 at step 3,000 improved both tasks over full
fine-tuning by 28 points on the microwave (paired 95% CI +16 to +40)
and 44.5 points on pooled placement (+36.5 to +52.5). For OCBench,
rank 16 reached 100/100 on the microwave but dropped to 38/100 on the
brick. Rank 64 achieved 65/100 on the brick and 84/100 on the tall block.

![Brick and tall-block success by rank with 95% Wilson intervals](results/franka_retention/regularization/lora_placements.png)

The [contact audit](results/franka_retention/regularization/grasp.csv)
confirmed simultaneous contact with both pads for at least 100 ms during
lift on all 3,632 successful placements across the new policies. Of those,
3,611 also passed the half-second stable-release diagnostic. FAST retry
exhaustion varied by policy. At step 3,000, raw TAMP rank 64 exhausted
retries on 49/200 placement scenes, including 45 after success. Those 45
still count as successes.

## Experiment design

- Each of OCBench, DATAFARM and raw TAMP provides 50 microwave demonstrations
  from the same 50 initial scenes. The two placement tasks are held out.
- Each policy gets 100 microwave trials, 100 brick-into-bowl trials and 100
  tall-block-into-bowl trials. The pooled placement rate gives equal weight
  to both tasks. All policies see the same seeds and 50 trials per camera
  rig per task. Physical success counts even if decoding fails afterward.
- We compare against untuned DROID and full fine-tuning at the same step.
  The 750- and 1,000-step full fine-tunes come from the [early replay](franka_filament.md#how-the-early-checkpoints-were-recovered).
  At 3,000 steps all methods have lost substantial placement performance.
- The plots show Wilson 95% intervals for success. The summary gives paired
  95% bootstrap intervals for differences from both controls using 10,000
  draws within task and rig. These intervals cover scene variation for one
  training seed. They do not account for comparing multiple settings.

### Weight interpolation

Use the 1,000-step checkpoint from each generator. For every parameter, use
`(1 − α) × untuned + α × fine-tuned` at α = 0.25,
0.50 and 0.75. The endpoints are the existing untuned and fully fine-tuned
evaluations. The evaluator restores both checkpoints as FP32, including
the vision encoder, and mixes once before inference. The full fine-tunes
were saved in BF16. No optimization or additional checkpoint export is
required.

### Low-rank adaptation

Train each generator at ranks 4, 16 and 64. Freeze every original weight,
including the image encoder and projector. Add independent factors
`W + A @ B` along the last two axes of each Gemma FAST query, key/value,
attention output, gated feed-forward and down projection. Each layer and
each head or gate has its own factors. The scale α/r is one at every rank.
Initialize A from a zero-mean normal distribution with standard deviation
0.01 and B to zero, so the starting policy is identical to untuned DROID.

The optimizer, demonstration sampler, batch size 8, seed 42 and 150-step
warmup to a constant 1e-5 match the full fine-tunes. We save the FP32
factors at steps 750 and 3,000 and reapply them to the frozen base for
evaluation. This tests a common learning rate across ranks. LoRA may
benefit from a separate learning-rate search.

## Reproduction

Use the Della experiment root containing the original full checkpoints,
expanded control evaluations, assets and demonstration data. Stage the
current files under `examples/franka_fast` in that root. The GPU array
indices 45–47 select the three microwave training sets.

```bash
set -euo pipefail
here=examples/franka_fast
sbatch "$here/retention_regularized.sh" soup 1000
deps=afterok
for rank in 4 16 64; do
  job=$(sbatch --parsable --array=45-47 --time=02:00:00 --time-min=01:15:00 "$here/train.sh" --retention --lora "$rank")
  deps="$deps:$job"
done
for step in 750 3000; do
  sbatch --dependency="$deps" --kill-on-invalid-dep=yes "$here/retention_regularized.sh" lora "$step"
done
```

Run the report from the repository root with `REMOTE` set to the Della
experiment directory in `host:path` form. Use `--partial` during evaluation
to see only tasks with all 100 outcomes. The default requires all 405
new batches and the 10 control policies.

```bash
root=work/retention/constant
bash examples/franka_fast/retention_long_sync.sh "$REMOTE" "$root"
PYTHONPATH=examples:examples/franka_fast python examples/franka_fast/regularization_report.py "$root" --out work/retention/reg
```

### Verify physical contact and replay examples

The optional [grasp check](../examples/franka_fast/retention_grasp_check.py)
reconstructs contacts from the saved poses of each successful soup and LoRA
placement. Run it with the [Filament environment](franka_filament.md#what-the-checkpoint-sees)
and the synced trajectories. Contact and tracking checks are diagnostic.

```bash
rsync -at --prune-empty-dirs --include='*/' --include='*-step1000-mix*/*/*.npz' --include='*-lora*-step*/*/*.npz' --exclude='*' "$REMOTE/rgb/filament/" "$root/rgb/filament/"
"$PY" examples/franka_fast/retention_grasp_check.py --root "$root/rgb" --regularized work/retention/reg
```

The comparison videos use the first additional scene for each task
(seeds 10020, 13060 and 14060) and play back at 4×. For the microwave
the untuned policy reaches 86% travel, below the 90% threshold. For the
tall block the untuned policy leaves the object's center 96.5 mm above
the table, above the 90 mm cutoff. The videos reflect the same thresholds
as the scored evaluations.

For example, after syncing the chosen seed from each run, use the
following command for the brick. Use `tabletop 14060` for the tall
block and `open_microwave 10020` with `--root "$root/retention"` and
the Classic environment for the microwave.

```bash
base=droid-ocbench-open_microwave-50
"$PY" examples/franka_fast/retention_rgb_video.py --root "$root/rgb/filament" bowl 13060 bowl.mp4 \
  --conditions untuned "$base-early-step1000" "$base-early-step1000-mix50" "$base-lora4-step3000" \
  --labels "Untuned DROID" "OCBench full · 1k" "OCBench 50/50 · 1k" "OCBench LoRA r4 · 3k"
```
