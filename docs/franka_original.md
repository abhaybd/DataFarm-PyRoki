# Upstream DATAFARM versus the JAX port on Franka

This experiment tests whether demonstrations produced by the two implementations
lead to similar policies. It uses two single-task π₀-FAST-DROID fine-tunes per
generator, with [the previous LoRA-64 settings](franka_regularization.md).
The upstream planner runs in a separate PyTorch/CUDA environment. Training and
policy rollout use the same OpenPI JAX code in both arms of the comparison.

See the [segment rankings](franka_style.md) for a direct comparison using
the motion encoder and posture prior.

## Results

**The port and the original produce different learning behavior.** Block
placement is the clearest test because it runs the upstream task planner.
After 3,000 steps, cuTAMP demonstrations led to 18.5 percentage points more
success on the training task and 37.75 points less on held-out placements.
On microwave opening, mean final success was similar across planners, but
the ranking changed with the training seed.

Ten training runs produced 20 checkpoints. We evaluated each on 300 episodes
and included 400 untuned trials, of which 300 came from the previous study.
Each entry averages two training seeds except for the untuned reference.
The pooled column combines only the two held-out bowl tasks.

| Training task | Generator | Training task at 750 | Training task at 3,000 | Brick at 3,000 | Tall block at 3,000 | Pooled at 3,000 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Block | Untuned | 5% | 5% | 55% | 81% | 68% |
| Block | JAX | 1% | 33% | 71.5% | 96% | 83.75% |
| Block | Upstream cuTAMP | 1.5% | 51.5% | 12.5% | 79.5% | 46% |
| Microwave | Untuned | 14% | 14% | 55% | 81% | 68% |
| Microwave | JAX | 36% | 73.5% | 60.5% | 89.5% | 75% |
| Microwave | Upstream pose | 48% | 72% | 57.5% | 84% | 70.75% |
| Microwave | Upstream joint | 66.5% | 67.5% | 53.5% | 80.5% | 67% |

### Block placement

![Block training and held-out task success with 95% intervals](results/franka_retention/original/block.png)

At 3,000 steps, both seeds favored cuTAMP on the disc (48% vs 27% and
55% vs 39%). Lifting accounts for much of the difference. In 200 trials
per generator the policies trained on cuTAMP lifted the cube 129 times
and placed it 103 times. The JAX policies lifted it 70 times and placed
it 66 times.

The change from untuned on the pooled bowl tasks was **+15.75 points**
for JAX (95% CI +8.75 to +23) and **−22 points** for cuTAMP (−28.75
to −15.25). The transfer gap was already 20.5 points at step 750.
On the brick at 3,000 steps, cuTAMP policies lifted it 58 times and
placed it 25 times, compared with 150 lifts and 143 placements for JAX.
Neither cuTAMP fit exhausted FAST retries on this task. This difference
spans grasping and placement. The study does not isolate a cause among
grasp selection, place orientation, path optimization and timing.

### Microwave opening

![Microwave training and held-out task success with 95% intervals](results/franka_retention/original/open_microwave.png)

At step 750 the upstream joint-goal variant led JAX by 30.5 points
(95% CI +21 to +40). By step 3,000, the JAX fits scored 56% and 91%,
upstream pose scored 77% and 67%, and upstream joint scored 75% and
60%. The pose advantage changed from +21 to −24 points between
training seeds. Similar averages cannot establish equivalence.
For context, the earlier [intact OCBench comparison](franka_ablation.md)
reached 98.5% opening and 70.5% pooled placement. Its training scenes
were selected separately.

### Paired differences at 3,000 steps

Entries are percentage points, upstream minus port, with pointwise 95%
intervals. For the block task, the pooled gap was −39 points for training
seed 42 and −36.5 for seed 43.

| Upstream method | Training task | Pooled placement |
| --- | ---: | ---: |
| Block cuTAMP | +18.5 (+8 to +29) | −37.75 (−43 to −32.5) |
| Microwave pose | −1.5 (−9 to +6) | −4.25 (−9.5 to +1) |
| Microwave joint | −6 (−14 to +1.5) | −8 (−13.75 to −2.25) |

Download [success rates](results/franka_retention/original/rates.csv),
[paired differences](results/franka_retention/original/deltas.csv),
[per-fit counts](results/franka_retention/original/runs.csv) and
[individual trials](results/franka_retention/original/trials.csv).
We reran six stalled batches on other Della nodes with the original
settings and scene IDs. Each requested evaluation appears once.

## What runs upstream

[The adapter](../examples/franka_fast/original_planner.py) imports the four
[pinned repositories](integration.md#upstream-implementation) directly. It reads
DATAFARM's `place_toys_on_plate.yaml`, calls TiPToP in process and bypasses the
real-camera, language and remote grasp services. The simulated object poses,
known grasp and high-level goal replace perception and M2T2. Neither arm of this
experiment measures perception quality. The upstream repositories have no local
source edits.

- **Block onto disc** exercises TiPToP's `run_planning`, including cuTAMP's
  particle search, posture selection, cuRobo motion refinement and TiPToP
  blending. It supplies one top grasp, a 4 cm cube, table and a 10.5 cm
  square planning surface inscribed in the 15 cm disc. MuJoCo uses the actual
  disc. The goal is an empty hand with the cube on the disc. The planner
  chooses the place pose. The port has a scripted transfer and center target.
- **Microwave, pose goals** uses the original cuRobo planner through TiPToP
  with cuTAMP's transit routine, a constrained approach to contact, four
  handle targets on the hinge arc, constrained retreat and joint return home.
  The approach can include an apex. This path has no explicit GMM branch
  selection. The microwave physics, mesh and door contacts run in MuJoCo.
  Only the table is in cuRobo's collision world for the microwave.
- **Microwave, joint goals** uses cuRobo IK with 36 seeds, requests 12
  candidates, applies cuTAMP's GMM posture selector, then uses
  `plan_single_js` for every leg. The task endpoints follow the port. This
  changes both endpoint selection and path constraints relative to pose goals.
  Upstream cuTAMP has no hinge operator, so both microwave sequences are
  local adaptations of the motion stack. Only the block experiment runs
  the full cuTAMP task planner.

The Panda/Robotiq tool-frame transform is checked with forward kinematics at
three joint configurations. The upstream grasp frame has a +90° yaw and
−2.8 mm axial offset relative to the simulated pinch site. We disable CUDA
graph capture for motion generation and use the unmodified encoder gradient
cost at 25,000. Re-converting the pinned checkpoint and posture archive
reproduced all 86 encoder and 8 prior arrays of the port exactly, including
dtypes. This checks the weights separately from solver behavior.

Both use encoder retiming, 0.0003 smoothing, 0.07 rad/s boundary speed,
0.70 and 0.55 s gripper holds and 50 Hz execution. The upstream robot
configuration supplies 2.175 or 2.61 rad/s and 15 rad/s² limits. The port
uses 2 rad/s and 20 rad/s². The port weights the encoder at 0.3 in a
different objective. It uses 32 waypoints at 0.15 s as the input clock.
cuRobo can optimize the interval before passing the interpolated plan to
TiPToP even with the same waypoint count. Neither version stretches the
demonstrations to a common duration.

## Matched training and evaluation

Every comparison uses 50 distinct scenes in the same order across methods,
alternating the two [DROID camera rigs](franka_retention.md). The microwave
pool starts with the earlier 50 training scenes and continues through
additional successful port replays. Block scenes start at zero. A scene
must work for every variant at 50 Hz and again with the 15 Hz action labels.
Block demonstrations must lift the object and release it at the destination.
We require three retimed strokes. If upstream returns unretimed segments
after an optimizer failure, we exclude that attempt. We reject penetration
and joint-limit violations. A tracking flag alone (peak joint error above
0.15 rad) does not disqualify an otherwise valid demonstration. Screens
are conditional on these candidate pools and end at the 50th match.

The adapters use rank and alpha 64, batch 8, training seeds 42 and 43,
150 warmup steps from 1e-7 to 1e-5 and a constant 1e-5 thereafter. We
evaluate both 750 and 3,000 updates. Each checkpoint gets 100 fresh
scenes per task on the same seeds across policies, with 50 per rig.
The training task uses MuJoCo Classic at 320×180. Two held-out placement
tasks use [Filament](franka_filament.md) at 1280×720. We use the same
untuned DROID trials across fits. The 30 s policy budget uses chunks of
eight actions, three retries for bad FAST chunks and a final settling
period. A later failed decode preserves earlier completions.
FAST exhausted its retries on 42 of 6,000 fine-tuned trials, including
17 where the policy had already completed the task. Those 17 count as
successes.

Microwave success requires at least 90% opening. Placement requires a
sustained lift of more than 5 cm, release and the correct final location.
The pooled transfer rate weights the brick and tall-block tasks equally.
All held-out scenes count regardless of the untuned policy's performance.
Transfer probes how prior skills change. It is an indirect test of agreement
with human demonstrations.

The pointwise 95% intervals use 10,000 scene bootstrap draws stratified
by task and camera, averaging both training seeds within each scene.
Differences pair the same scenes and training seeds. These intervals are
conditional on the two fitted policies. Inspect the individual seed
results for optimization variability. There is no equivalence margin or
multiple-comparison correction.

## How close are the demonstrations?

We obtained 50 matched block scenes from 51 attempts. One upstream
plan returned unretimed segments. On microwave, four joint-goal attempts
failed to open the door, leaving 46 of the previous 50 training scenes.
The next four scenes passed for all three methods. One successful joint-goal
opening had a tracking flag. The initial block-on-table collision warning
from cuTAMP did not prevent planning. We verified the executed trajectories
in MuJoCo. The screens archive the attempts in selection order for
[block](results/franka_retention/original/block_screen.csv) and
[microwave](results/franka_retention/original/open_microwave_screen.csv).

Medians over the 50 [executed replays](results/franka_retention/original/motion.csv)
for each method show shorter demonstrations upstream. The two stacks use
similar total arm travel, even when the configurations differ considerably.

| Task and generator | Action duration (s) | Joint path length (rad) | Joint RMSE vs port (rad) | Wrist difference at release (rad) |
| --- | ---: | ---: | ---: | ---: |
| Block, JAX | 24.03 | 7.65 | — | — |
| Block, upstream cuTAMP | 21.87 | 7.63 | 0.515 | 1.463 |
| Microwave, JAX | 22.40 | 6.38 | — | — |
| Microwave, upstream pose | 20.63 | 6.16 | 0.097 | 0.094 |
| Microwave, upstream joint | 20.13 | 6.35 | 0.087 | 0.042 |

We sample the measured seven-joint configuration at the 15 Hz label times.
Path length sums the Euclidean increments. RMSE matches the three phases
before grasp, while carrying or pulling, and after release using 101 points
per phase. Wrist difference is the absolute difference in joint seven at the
first release command. On block, that joint differed by only 0.123 rad at
grasp. cuTAMP has freedom to choose the final yaw. On microwave, cuRobo's
median per-scene leg interval was 0.048 s for pose goals and 0.049 s for
joint goals before retiming. The high-level block wrapper exposes the
retimed trajectories only.

## Reproduction

Use a CUDA machine with Pixi, uv, Git and the shared Franka asset cache.
Set `TORCH_CUDA_ARCH_LIST` to the target architecture when cross-compiling
(12.0 here). The [setup script](../examples/franka_fast/original_setup.sh)
fetches exact revisions, checks both weight hashes and builds the cuRobo
extensions in TiPToP's frozen Pixi environment. The port stays in the
standard project environment. Run from the repository root.

```bash
bash examples/franka_fast/original_setup.sh
export PYTHONPATH=examples:examples/franka_fast:src
script=examples/franka_fast/original_data.py
python "$script" generate --mode datafarm --task block --target 65
bash examples/franka_fast/original_generate.sh --task block --target 52
bash examples/franka_fast/original_generate.sh --task open_microwave --target 54
bash examples/franka_fast/original_generate.sh --task open_microwave --mode original_js --target 53
for task in block open_microwave; do
    python "$script" select --task "$task"
done
```

For microwave generation, stage the previous DROID port traces and replays
in `work/original/port/{droid-traces,droid-replay}/open_microwave` and the
previous run manifest as given in `original_data.REFERENCE`. For a clean
rerun use `--seeds` with the ordered scene IDs from the relevant screening
CSV for all generators and selection, including `--mode datafarm`. Generation
skips existing attempts. Increase the target if numerical variation leaves
fewer than 50 matches. GPU optimization can yield different demonstrations.

Stage a fresh Della experiment root as in the [LoRA study](franka_regularization.md)
with `initialization.txt` set to `pi0_fast_droid`, the same assets, cache,
runtime, `logs` and `examples`. Copy `work/original/selected/` into its
`work/droid-replay/`. Run the following from that root.

```bash
for start in 10000 10020 10040 10060 10080; do
    sbatch --array=0 examples/franka_fast/retention.sh --start "$start"
done
bash examples/franka_fast/original_submit.sh block
bash examples/franka_fast/original_submit.sh open_microwave
```

The arrays render in ten-scene shards, train one adapter per GPU and
evaluate in 20-scene batches. For the report, keep the previous expanded
untuned microwave and placement results in `work/retention/constant`.
Run locally with Matplotlib available.

```bash
bash examples/franka_fast/retention_long_sync.sh "$REMOTE" work/original/experiment
python examples/franka_fast/original_motion.py
python examples/franka_fast/original_report.py
python examples/franka_fast/original_video.py block 0 block.mp4
python examples/franka_fast/original_video.py open_microwave 1 microwave.mp4
```

For policy videos, sync the matching trajectory NPZs and results JSONs
and follow the [replay instructions](franka_regularization.md#verify-physical-contact-and-replay-examples).
The examples use training seed 42 at step 3,000. The evaluation scenes
are 10000 and 10020 for block, 10020 for microwave, and 13000 and
13060 respectively for held-out brick placement.
