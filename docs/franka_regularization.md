# Preserving pick-and-place while learning microwave opening

We compare two ways to limit forgetting in π₀-FAST-DROID. Weight interpolation
uses an existing full fine-tune. Low-rank adaptation (LoRA) trains only new
parameters. Both experiments use the [same scenes, cameras and task
criteria](franka_filament.md#training-and-evaluation-protocol) as the
constant-rate full fine-tunes.

## Experiment design

- Each of OCBench, DATAFARM and raw TAMP provides 50 microwave demonstrations
  from the same 50 initial scenes. The two placement tasks are held out.
- Each policy gets 100 microwave trials, 100 brick-into-bowl trials and 100
  tall-block-into-bowl trials. The pooled placement rate gives equal weight
  to both tasks. All policies see the same seeds and 50 trials per camera
  rig per task. Physical success counts even if decoding fails afterward.
- We compare against untuned DROID and full fine-tuning at the same step.
  The 750-step full fine-tunes come from the [early replay](franka_filament.md#how-the-early-checkpoints-were-recovered).
  At 3,000 steps all methods have lost substantial placement performance.
  The 12,000-step checkpoints test recovery after near-total forgetting.
- The plots show Wilson 95% intervals for success. The summary gives paired
  95% bootstrap intervals for differences from both controls using 10,000
  draws within task and rig. These intervals cover scene variation for one
  training seed. They do not account for comparing multiple settings.

### Weight interpolation

For every parameter, use `(1 − α) × untuned + α × fine-tuned` at α = 0.25,
0.50 and 0.75. The endpoints are the existing untuned and fully fine-tuned
evaluations. The evaluator restores both checkpoints as FP32, including
the vision encoder, and mixes once before inference. The full fine-tunes
were saved in BF16. No optimization or additional checkpoint export is
required. Both 3,000 and 12,000 steps use this procedure.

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
soup=$(sbatch --parsable --array=0-134%15 "$here/retention_regularized.sh" soup 3000)
sbatch --dependency=afterany:"$soup" "$here/retention_regularized.sh" soup 12000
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
to see only tasks with all 100 outcomes. The default requires all 540
new batches and the 10 control policies.

```bash
root=work/retention/constant
bash examples/franka_fast/retention_long_sync.sh "$REMOTE" "$root"
PYTHONPATH=examples:examples/franka_fast python examples/franka_fast/regularization_report.py "$root" --out work/retention/reg
```
