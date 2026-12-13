# Rigid runtime facade

`simphysica.runtime.RigidSimulation` is the reusable simulation boundary for
downstream task packages. It uses Newton (`newton.ModelBuilder`, `newton.Model`,
`newton.State`, `newton.Control`) strictly as its scene modeling and state I/O
layer, and owns double buffering, collision, controls, contacts, solver
selection, snapshot/reset, diagnostics, and viewer lifecycle.

## Contract

- Positions are meters and orientations are `xyzw`.
- Body, joint, link, and contact queries return fixed-shape NumPy batches.
- `SimulationState` resolves the active buffer on every access.
- `StateSnapshot` includes body/joint state, control targets, force/actuation,
  frame, and time; full reset restores both buffers and clears contacts.
- Joint position-coordinate indices and velocity/control DoF indices are kept
  distinct.
- `PhysicsConfig(xpbd_joint_linear_relaxation=0.7,
  xpbd_joint_angular_relaxation=0.4)` exposes XPBD joint correction factors.
  Both are keyword-only and must be finite in `(0, 1]`. These settings only
  affect the XPBD solver.
- `PhysicsConfig(joint_reactions=True)` requests the incoming joint reaction.
  `get_body_state().parent_wrench` contains `[E, B, 6]` world-frame
  force/torque at each body's center of mass, in N and N·m; it is `None` by
  default.
- `PhysicsConfig(contact_forces=True)` requests solved contact wrenches.
  `get_contacts().force` then returns `[C, 6]` world-frame force/torque in N and
  N·m, using the same row ordering as the contact batch. It is `None` when
  disabled. Forces describe the most recent solved substep; callers collecting
  episode peaks should sample each substep.
- A viewer is optional. When present, camera mounts and physics timestamps are
  synchronized after reset and every step.
- `step(..., before_substep=...)` supports task-level target interpolation
  while preserving one public frame/time update for the whole substep batch.
- `PhysicsConfig(enable_multiccd=True)` enables native multi-CCD contact
  generation, with up to four contacts per geometry pair. This preserves a
  supporting contact patch for flat mesh faces and grasps. It applies to native
  rigid collision detection; externally supplied contacts keep their own
  generation rules. Geometry pairs with positive margins still produce a single
  contact. The option defaults to `False` and is keyword-only.
- Native plane/cylinder contact uses a stable radial projection, including
  parallel and antiparallel axes on rotated planes. Float32 rotation roundoff
  does not turn a separated cylinder into penetrating contact.
- `PhysicsConfig(noslip_iterations=3, noslip_tolerance=1e-6)` enables the
  no-slip post-solver on the rigid backend. The defaults remain zero iterations
  and tolerance `1e-6`. Iterations must be a nonnegative integer and tolerance
  finite and nonnegative; zero tolerance runs the requested iteration count.
  No-slip requires a rigid backend (`rigid`, `rigid_xpbd`, `rigid_sph`,
  `rigid_xpbd_sph`) and rejects the discrete integrator.
- Solver convergence normalization uses the inertia trace of movable DOFs for
  both the primary and no-slip solver, reading live body flags so artificial
  kinematic locking armature does not stop loaded contacts early.
- `PhysicsConfig(solver="rigid", rigid_native_contacts=True)` selects the native
  rigid collision stage (`simphysica/solvers/rigid_broadphase.py`,
  `rigid_sap.py`, `rigid_convex.py`, `rigid_primitive.py`) instead of the
  external `CollisionPipeline` contacts. `rigid_native_contacts` is keyword-only
  and defaults to `False`.
- Contact forces act on shape0's body, with world-frame torque about that
  body's COM. Contact points are body-local; the normal points from shape1
  toward shape0.
- `implicitfast` steps solve both smooth acceleration and constraints with
  the effective inertia `H = M - dt * df/dv`, including actuator and passive
  velocity damping. Integration then advances the solved acceleration once.
  Enabled no-slip also uses this same effective inertia.
- `notify_newton_model_changed(newton.ModelFlags.CONSTRAINT_PROPERTIES)`
  notifies the selected backend after explicit changes to the public model,
  such as enabling equality constraints. This synchronizes buffers in place and
  clears old contacts while leaving state and time unchanged.

## Coupled XPBD proxy momentum

The coupled rigid/XPBD adapters (`RigidXPBDSolver`, `RigidXPBDSPHSolver`)
preserve small proxy velocities that represent appreciable momentum for an
articulated proxy with a large effective mass. Body-delta application and
velocity preservation share one kernel and one writeback.

## Optional computation reductions

The following `PhysicsConfig` options preserve the timestep, contact geometry,
iteration limits, convergence tolerance, and global line search. They are
disabled by default in the reusable runtime; downstream applications can opt in
separately.

- `block_solve=True`: for GPU systems with at least 64 DOFs and multiple
  articulated trees, rebuild connected components of the **current upper
  Hessian** on the GPU before every factorization. Components up to 32 DOFs use
  batched Cholesky; larger components select the full bordered factorization
  (`simphysica/solvers/hessian_solve.py`, up to `nv_pad` 512) for that world.
  Only elliptic Newton solves partition; pyramidal (incremental) models factor
  in full from the first solve, so later incremental updates have a valid
  cached factor. Work buffers belong to each solver context.
- `sph_neighbor_cache=True`: within each IISPH pressure solve, store up to 128
  neighbors and kernel gradients per particle in the original traversal order.
  Positions are fixed throughout these iterations and rebuilt at the next
  pressure solve. WCSPH is unaffected.
- `sph_prune_contacts=True`: reject fluid/rigid pairs outside current expanded
  world AABBs before soft-contact evaluation. Bounds include the original shape
  margin, particle radius, and soft-contact margin.
- `narrow_phase_cooperative=True`: for CUDA pipelines containing collidable
  convex hulls with at least 256 vertices, assign a full warp to each GJK/MPR
  pair. Distribute the support scan across lanes and break ties by the lowest
  vertex index; only lane zero writes contacts.
- `narrow_phase_num_threads=4096`, together with `narrow_phase_block_dim=64`,
  controls the rigid narrow-phase launch geometry.

These paths support CUDA graph replay. Setting an option to `False` (or `None`
for launch settings) restores the corresponding default path.

The rigid compiler (`simphysica/solvers/rigid_compiler.py`) compiles a
`newton.Model` directly into `RigidModel` / `RigidData` without external rigid
solver dependencies, retaining collisions beneath geometry-free carrier frames.
CPU execution is supported without CUDA graphs.

`simphysica.output.CameraViewerMixin` supplies stable named-camera registration,
intrinsics, camera-to-world extrinsics, and mount tracking. `TiledCameraViewer`
uses Newton `SensorTiledCamera` for batched RGB/depth/instance/semantic
attachments on CUDA and registers per-particle colors for fluid observations;
`RealtimeViewerGL` remains a one-camera RGB debug fallback.
Tiled pinhole rays use the full registered intrinsic matrix, including separate
focal lengths, skew and an off-center principal point, at pixel centers. Camera
poses follow the graphics convention (+X right, +Y up, -Z forward). Tiled depth
is ray-hit distance from the optical centre in meters; clients requiring
optical-axis depth must apply the ray's forward component. `near` and `far`
bound the primary-ray distance. Near geometry is skipped before intersection,
so it cannot hide farther objects; far-clipped pixels have zero depth/color
and a background instance ID.

`simphysica.solvers.sph_rigid_coupling.SphRigidCoupler` converts particle-shape
contacts into WCSPH boundary forces and equal-and-opposite body wrenches.
Downstream task adapters can subcycle WCSPH and synchronize its device-resident
particle range through `RigidSimulation.sync_particle_range()`.

Rigid contact buffers are never allowed to truncate silently. If collision
detection reports more generated contacts than `PhysicsConfig.rigid_contact_max`,
`step()` raises `SimulationDivergedError` with the observed count and required
setting.

`set_shapes_active()` rebuilds the cached collidable-shape candidate sets.
Changing only `model.shape_flags` is insufficient: the SAP world map is built
at construction. Direct shape-flag edits followed by
`notify_newton_model_changed(SHAPE_PROPERTIES)` refresh the same pipeline. This
can disable collisions while keeping `VISIBLE` set, for sleeping proxies.

Collision runs through `simphysica.solvers.collision_pipeline.CollisionPipeline`,
which allocates the broadphase, narrowphase, mesh reducer, and `Contacts`
buffers directly and launches the local AABB, segmented SAP, narrow-phase,
mesh, and particle/shape Warp kernels. It raises at construction for
configurations without a local implementation: broad phases other than `"sap"`,
explicit pairs, hydroelastic SDF, heightfields, `reduce_contacts=False`,
deterministic contact sorting or matching, `requires_grad`, full-surface soft
contacts, and particle/shape contacts with shape types other than box, cylinder
and unit-scale (convex) meshes. `SimulationWorld` likewise rejects
`solver="vbd"` and `solver="xpbd"` with particles.

Rebuilding these buffers invalidates an existing CUDA graph. Stepping then
raises an error until `capture_cuda_graph()` is called again; a previously
captured controller is never silently replaced by an ordinary physics step.
Batch shape activation changes when possible to avoid rebuilding repeatedly.

## CUDA graph observations

`capture_cuda_graph(after_substep=observer)` captures fixed-shape device work
immediately after every solved substep, after contact export and state-buffer
selection. This also works with `cuda_graph_host_callbacks=True`: host controls
still run before physics, while the observer's kernels and copies replay inside
the graph. The Python observer runs only during capture. It must not synchronize,
allocate changing buffers, or mutate physical state. Keep observer buffers alive
and reset its counters after capture/reset; capture is not a recorded sample.

`get_contact_buffers()` returns borrowed `DeviceContactBuffers`: a device-side
int32 count, fixed-capacity shape IDs and optional float32 spatial wrenches.
`get_coupling_wrench_buffer()` exposes the corresponding per-body soft-coupling
loads where supported. Neither call copies or synchronizes. Consumers mask by
the active count, check capacity/nonfinite values, and never write these buffers.
For owned CPU arrays use `get_contacts()` / `get_coupling_wrenches()`;
`get_contacts()` copies only the active prefix, including zero-length batches.

For per-substep CPU safety decisions, reduce force magnitudes/flags on the GPU,
then capture `wp.copy(pinned_host_array, device_summary)` in the observer.
Synchronize the producing stream before reading the pinned host array. This
removes repeated full-array transfers and Python copy launches; it does not
remove the synchronization required when Python needs the current result.
Monitoring solely at a policy boundary can instead accumulate on-device across
substeps, provided the caller preserves peaks, durations and transient events.
The runtime does not set task thresholds or lower measurement frequency.

## Environment

The package metadata and lock support Python 3.11 or newer. The runtime tests
were executed on Python 3.13/Newton 1.2 and Python 3.11/Newton 1.4. Nix runs
must forward native libraries:

```bash
LD_LIBRARY_PATH=$NIX_LD_LIBRARY_PATH \
WARP_CACHE_PATH=/tmp/simphysica-warp-cache \
python -m pytest tests/runtime tests/output/test_camera_capture.py -q
```
