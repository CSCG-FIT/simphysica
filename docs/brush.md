# Reduced GPU ink brush

`simphysica.runtime.BrushSimulation` provides a reusable, deterministic wet-bristle
bundle model. It consumes a measured undeformed tool-tip position, shaft axis,
and elapsed time in metres/seconds. It owns GPU bristle bend/plastic memory,
per-bundle remaining ink, and a float32 opacity atlas. It knows no character,
robot, task score, or goal path. C1 is an actual caller; an external tool-path
experiment is also provided in RoboBench.

## Sources and implementation choice

[Chu and Tai, *An Efficient Brush Model for Physically-Based 3D Painting*,
Pacific Graphics 2002](https://repository.hkust.edu.hk/ir/bitstream/1783.1-115/1/PG02.pdf)
models flattening/spreading, lateral friction and wet-brush plasticity, with
constrained energy minimization of a skeleton and surface. It stores ink and
moisture at tuft nodes. This motivates retaining deformation and per-bundle ink
history. Our implementation is original and substantially reduced: it does not
implement the paper's surface minimizer, nonlinear spine energy, or pore-plane
constraints. No paper/source code was copied.

[libmypaint's official settings](https://github.com/mypaint/libmypaint/blob/master/brushsettings.json)
include pressure, fine/gross speed, stroke angle and stylus tilt. This is a useful
control-design reference, but the library is a CPU 2D mark-making engine rather
than the requested GPU measured-3D-pose solver. We do not import, port, or vendor
libmypaint; no additional dependency or license change is introduced.

The implemented compromise has 32 deterministic golden-angle bristle bundles,
not one painted line. Press depth gives spread width
`w = .002 + .010 * (depth / .005)**.6`, consistent with the RoboBench V3 baseline.
Tilt elongates and shifts the footprint. Drag is proportional to measured tip
velocity and bounded by spread radius; an exponential relaxation retains bend
through turns, with a slower plastic rest offset. These are phenomenological
parameters, not measured hair material constants. Per-bundle ink depletes and
transfer falls with speed. CUDA rasterization integrates each bundle's swept
contact with bounded Beer–Lambert opacity. Zero pressure/airborne travel adds
no ink and never bridges into the next contact stroke. Pressure and tilt outside
the declared supported envelope are ignored, not converted into arbitrary ink.

This produces pressure-dependent width, trailing deformation at corners,
partial-opacity dry marks, and lift gaps. It does **not** simulate individual
hair collisions, liquid capillarity, inter-bundle fluid exchange, watercolour,
ink dispersion in paper, or two-way force feedback to the rigid robot. It is
appropriate for controlled brush feasibility and can be calibrated later.

## API and device semantics

```python
from simphysica.runtime import BrushConfig, BrushSimulation

with BrushSimulation(BrushConfig(shape=(256, 256)), device="cuda:0") as brush:
    brush.step([.025, .025, -.002], [0, 0, 1], .01)
    opacity = brush.opacity_numpy()   # synchronizes and copies to CPU
    state = brush.state_numpy()       # independent CPU copies, metres/seconds
```

The paper lies in world XY at `paper_z_m`; the shaft axis points away from it.
The supplied tip is the undeformed tip, so positive pressure depth places that
point below the paper. Arrays use `(x_pixel, y_pixel)` and `pixels_per_m`.
Inputs must be finite, the axis normalized, and `0 < dt <= .1` seconds. The
runtime accepts CPU for alignment testing and CUDA for actual task execution.
`reset()` restores ink and brush memory for independent episodes; `close()`
rejects further use. Scene loading and rendering belong to callers.

`initial_ink` sets normalized starting ink loading in `[0, 1]` (default `1`).
Zero gives a dry brush that cannot mark paper; lower loading gives lighter marks
under the same measured motion. Reset restores the configured loading. It does
not represent a simulated dip into an inkstone or liquid absorption. The probe
labels tilted/fast motion separately from its actual low-ink comparison.

`tests/test_brush.py` checks pressure footprint growth, lift/no-bridge,
finite bounded opacity, retained deformation, reset determinism, tilt response,
input rejection and CPU/CUDA float32 agreement (`atol=2e-5, rtol=2e-4`).
No bitwise cross-device identity is assumed for exponential kernels.
