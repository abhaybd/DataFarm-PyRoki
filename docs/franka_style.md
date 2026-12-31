# How DATAFARM scores the Franka demonstrations

The frozen encoder favors the upstream joint-goal microwave demonstrations
on average. The posture prior favors the JAX port. Both estimates use
the DROID statistics already in the checkpoints. No human examples are
needed at scoring time.

The [frozen policy comparison](franka_nll.md) tests how these scores and
action likelihood rank the same datasets against LoRA-64 outcomes.

![Motion and posture scores with 95% intervals](results/franka_style/style.png)

## Matched DROID demonstrations

We use the training demonstrations from the [upstream comparison](franka_original.md)
and [regularization study](franka_regularization.md). The microwave comparison
includes the 46 scenes common to all five methods. Block placement has 50
paired scenes from the two generators in the upstream study. Each scene
contributes 12 random windows per method. Both scores favor smaller values.

| Task and method | Mean motion D² (95% CI) | Median window D² | Mean posture NLL (nats/frame) |
| --- | ---: | ---: | ---: |
| Microwave, upstream joint goals | 3.73 (3.50–3.97) | 3.21 | 2.75 |
| Microwave, upstream pose goals | 3.96 (3.74–4.19) | 3.36 | 2.86 |
| Microwave, JAX port | 4.50 (4.02–5.13) | 3.61 | 1.91 |
| Microwave, OCBench | 4.67 (3.82–6.07) | 3.42 | 4.32 |
| Microwave, raw TAMP | 390.32 (330.12–452.28) | 17.14 | 3.72 |
| Block, upstream cuTAMP | 14.96 (3.69–34.93) | 2.36 | 4.89 |
| Block, JAX port | 16.86 (5.31–35.84) | 2.09 | 1.76 |

On microwave, both upstream methods score closer to the DROID latent
center than the port on average. Joint goals minus JAX gives −0.77
(95% CI −1.35 to −0.31), and pose goals minus JAX gives −0.54
(−1.17 to −0.07). The two upstream methods are hard to separate
(−0.23, −0.45 to +0.01). OCBench and the port also overlap in a
paired comparison (+0.16, −1.01 to +1.75). Raw TAMP has a long upper
tail. Even its median is well above the others.

On block, outliers dominate the means. The paired upstream minus JAX
difference is −1.90 (−24.02 to +18.82). JAX has the smaller mean
within 30 of the 50 scenes. The posture difference is clearer at
+3.13 nats per frame (+2.30 to +3.96).

The planner uses these learned scores as objectives, so this measures
agreement with its own models. It cannot establish human preference
or predict which policy will transfer best. For example, upstream
cuTAMP and JAX were hard to distinguish on block motion distance, yet
their policies differed by 37.75 points on held-out placement.

## Earlier five-task benchmark

The [earlier study](franka_faithful.md) uses a different reset, 50 Hz
demonstrations and fixed-time raw TAMP. These are independent comparisons.
We intersect the three training manifests within task and weight tasks
equally in the pooled score.

| Task | Shared scenes | JAX D² | OCBench D² | Fixed-time TAMP D² |
| --- | ---: | ---: | ---: | ---: |
| Block | 89 | 15.51 | 109.46 | 14.53 |
| Brick into bowl | 94 | 13.58 | 127.22 | 214.06 |
| Open drawer | 54 | 12.90 | 7.29 | 109.07 |
| Open microwave | 80 | 4.01 | 129.00 | 440.11 |
| Hang mug | 77 | 6.99 | 61.15 | 36.06 |
| Pooled | 394 | **10.60** | 86.82 | 162.76 |

A smaller 76-scene intersection adds the joint-limit TAMP variant.
The corresponding mean D² scores are 10.50 for JAX, 102.76 for
OCBench, 158.52 for joint-limit TAMP and 174.89 for fixed-time TAMP.
The paired OCBench ablation replays are also scored separately.

## Scoring and reproduction

1. Sample measured joint positions from the simulation. Interpolate
   the seven arm angles on a uniform 15 Hz grid. For the DROID
   replays stop at the training label horizon, before extra settling.
   Preserve the duration of each demonstration.
2. Match DATAFARM's reference length range by drawing 50–95 frames
   uniformly, capped at the shortest available trajectory in each
   comparison. Share the length and random relative start between
   methods within a scene. Windows may overlap. The same relative
   time need not correspond to the same contact phase.
3. Calculate velocity, acceleration and jerk inside each window. Encode
   the standardized channels with the [frozen model](model.md) and
   compute the squared Mahalanobis distance D² of the 16-D latent
   mean to the stored DROID cluster. This is twice the Gaussian latent
   negative log density up to an additive constant. It measures
   centrality in the learned representation. The checkpoint records
   a mean reference D² of 7.04. An individual score below it does
   not imply a motion is more human than a human demonstration.
4. Independently average the [DROID posture GMM](selection.md) negative
   log density over frames. This is a configuration score in joint
   coordinates. The two model scores have different units and remain
   separate.
5. Rank by the mean of the per-scene means. Resample whole scenes
   within task for 10,000 paired bootstrap draws, retaining all windows
   from each scene. Intervals are pointwise, conditional on the sampled
   windows. The 4,824-window validation against the original PyTorch
   encoder, including extreme scores, had maximum absolute error
   divided by (1 + D²) below 0.000011.

[Rankings and intervals](results/franka_style/rankings.csv) include
differences from JAX or the intact OCBench ablation control. The
[30,456 window scores](results/franka_style/segments.csv.gz) include
the 15 Hz start index, length, generator and rank within experiment
and task. The archive's additional joint-limit trials enter only the
smaller matched comparison in the summary. Video examples are ordered
by mean motion score and use the best or upper median window for each
generator, with a common right exterior viewpoint for inspection.

From the project root with the local experiment caches listed in
[the scorer](../examples/franka_fast/style_rank.py), run

```bash
export PYTHONPATH=examples:examples/franka_fast:src
python examples/franka_fast/style_rank.py
python examples/franka_fast/style_plot.py
MUJOCO_GL=egl python examples/franka_fast/style_video.py
```
