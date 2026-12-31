# Does selecting demonstrations by frozen policy likelihood improve transfer?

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
