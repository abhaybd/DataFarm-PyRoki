# Trajectory segment retiming

The [JAX implementation](../src/datafarm_pyroki/retiming.py) ports TiPToP's
[encoder retimer](https://github.com/SamratSahoo/tiptop/blob/013c27a48389db70208f9edb696d137dd5137f02/tiptop/encoder_retiming.py)
and [geometry fit](https://github.com/SamratSahoo/tiptop/blob/013c27a48389db70208f9edb696d137dd5137f02/tiptop/trajectory_blending.py).
It runs after geometric planning with the same frozen motion encoder.
The default configuration follows the [released DATAFARM task](https://github.com/SamratSahoo/DATAFARM/blob/fd403ea6eb16163261a13439fe9bbc10a980f50d/data_collection/configs/place_toys_on_plate.yaml).

## Migrating from the modified retimer

The [previous implementation](https://github.com/abhaybd/DataFarm-PyRoki/blob/788acacd362deacda878b7c29102ab3c66a9ff20/docs/retiming.md)
used a quintic clock and added profile variation, profile deviation, duration,
acceleration and jerk penalties. The current optimizer drops those five terms
and ranks only the final iterate of each start. Remove the corresponding
weight arguments, `clock_interpolation` and `regularization_rate_hz` from
`RetimeConfig`. Results no longer contain `regularization_cost` or `motion_cost`.
`path_positions` now contains the resampled knots. The default smoothing
changed from zero to 0.0003. The three-cube demo now uses the plan API's
0.07 rad/s gripper boundary target in place of its previous zero override.
Regenerate saved plans before comparing motion or scores.

## Path and clock

A segment joins consecutive motion legs between gripper actions or plan
boundaries. Drop consecutive waypoints within 0.0001 joint-space distance
of the last retained point, preserving both exact ends. A segment needs at
least three remaining points. Parameterize by cumulative chord length.
Fit a smoothing spline per joint with smoothing 0.0003. For fewer than
six points or an ill-conditioned fit, use a natural cubic. Evaluate the
splines at 64 equally spaced chord-length knots and pin the endpoints.

The optimizer and emitter both interpolate linearly between these knots.
Even zero smoothing can alter the original path because the spline is
resampled. Recheck collisions, attachments and task constraints after
retiming. The optimizer leaves the knot positions fixed.

The clock uses cumulative shares of `softmax(tanh(theta))` as normalized
arrival times. A separate parameter `span` is duration in encoder frame
intervals. Duration normally ranges from 0.2 to 2 times the source
duration, bounded by 0.8 and 20 seconds. When the computed upper bound
is at or below the lower bound, TiPToP sets it to 1.5 times the lower
bound. Explicit `duration_bounds` override this rule.

## Optimization and selection

Batched Adam starts at 16 logarithmically spaced interior durations with
uniform profiles. It takes 500 steps with profile learning rate 0.08
and span learning rate 0.0375 times the allowed span range. Project span
back into its bounds after each update. The default score uses the
reference Gaussian mean as the target.

- Sample at the encoder rate (15 Hz for DROID), using frame index divided
  by span as clock input. Apply the soft prefix mask
  `clip(span - frame_index, 0, 1)` with padding-aware encoder inference.
- Minimize squared latent Mahalanobis distance plus 50 times summed
  squared errors for positive boundary speed targets. Measure speed one
  encoder frame inside each end, over the encoder-mapped coordinates.
- Emit the final iterate from each start at approximately `output_dt`.
  Reject candidates that exceed joint velocity or acceleration caps
  or fail an optional `trajectory_validator(positions, times)`.
- Resample each surviving emitted motion at the model rate. Choose the
  lowest unweighted emitted Mahalanobis score. Both `style_cost` and
  `objective` report this score. The separate `boundary_cost` is diagnostic.
  If no candidate passes, raise `RetimingError`.

The selected segment has uniform timestamps and actual timestep
`duration / (samples - 1)`. Velocity and acceleration use finite
differences of sampled positions. A zero speed target pins the reported
endpoint velocity after checking derivatives. It does not impose easing
on the position samples. `source_times` allows nonuniform input timestamps
for the original motion score.

## Plan integration

`retime_plan` groups motion legs, uses a soft 0.07 rad/s target next to
gripper events and requests zero velocity at absolute plan endpoints.
Gripper payloads, identifiers, order and dwell durations are preserved.
There is no episode length matching. `plan.events` holds the resulting
timestamps. The caller controls execution.

The port supports explicit joint maps, model-specific rates and joint
counts, and caps in robot coordinate order. For optional alternate
targets, pass either a fixed `target_latent` to the segment API or a JAX
PRNG `key`. The key draws one Gaussian target per segment, shared by all
starts and the ranking pass. The default mean target needs no key.

The whole-plan wrapper retains a separate validation pass. It recomputes
derivatives on the stitched timeline, checks interval speeds, and checks
limits across holds and reversals before pinning reported endpoint
velocities. These checks cover the sampled timeline only. They do not
model starting from rest before it or stopping after it. A validator receives local segment
times for candidate checks and absolute plan times for the final check.
The library never silently substitutes an unretimed segment.

## Checking against TiPToP

The tests compare the loss and its clock and span gradients with PyTorch.
An optional test also runs the pinned TiPToP optimizer using the converted
checkpoint, comparing the emitted path, timestep and score after two Adam
steps. Floating-point differences can grow over many iterations and
change the winning start. Production inference and retiming require
neither PyTorch nor TiPToP.

For the optional comparison, download just the two reference modules.
The [test adapter](../tests/reference/tiptop.py) checks their pinned hashes
and supplies a CPU scorer using the converted checkpoint.

```sh
rev=013c27a48389db70208f9edb696d137dd5137f02
mkdir -p work/timing-src/tiptop
for module in encoder_retiming trajectory_blending
do
  curl -fsSL "https://raw.githubusercontent.com/SamratSahoo/tiptop/$rev/tiptop/$module.py" \
    -o "work/timing-src/tiptop/$module.py"
done
PYTHONPATH=tests:work/timing-src uv run --frozen pytest tests/test_retiming.py
```
