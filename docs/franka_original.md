# Upstream DATAFARM versus the JAX port on Franka

This experiment tests whether demonstrations produced by the two implementations
lead to similar policies. It uses two single-task π₀-FAST-DROID fine-tunes per
generator, with [the previous LoRA-64 settings](franka_regularization.md).
The upstream planner runs in a separate PyTorch/CUDA environment. Training and
policy rollout use the same OpenPI JAX code in both arms of the comparison.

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
