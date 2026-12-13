# SimPhysica

SimPhysica (Python package `simphysica`) is a Warp-based physics simulation
runtime and offline/tiled camera facade. It is the physics engine of
[RoboShadow](https://github.com/CSCG-FIT/roboshadow); its renderer is
[SimOptica](https://github.com/CSCG-FIT/simoptica).

- **Rigid runtime facade**: [docs/rigid_runtime.md](docs/rigid_runtime.md)
- **Brush simulation**: [docs/brush.md](docs/brush.md)
- **License**: Apache License 2.0, see [LICENSE](LICENSE)
- **Third-party notices & licenses**: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)

## Architecture

- **Modeling & State I/O**: Uses Newton (`newton.ModelBuilder`, `newton.Model`,
  `newton.State`, `newton.Control`, `newton.Mesh`) strictly as the scene
  description and state/control container layer.
- **Local Warp Solvers (`simphysica/solvers/`)**:
  - Direct `newton.Model -> RigidModel / RigidData` compiler (`rigid_compiler.py`)
  - Articulated rigid-body dynamics & constraint solver (`rigid_solver.py`,
    `rigid_step.py`, `constraint_*.py`)
  - Broadphase, narrowphase, convex, primitive, and SDF mesh collision pipeline
    (`collision_*.py`, `rigid_broadphase.py`, `rigid_sap.py`, `rigid_convex.py`,
    `rigid_primitive.py`)
  - Coupled rigid + XPBD deformables (`rigid_xpbd_coupled.py`, `xpbd_*.py`)
  - SPH fluids: WCSPH, IISPH, DFSPH, and rigid-fluid coupling (`sph_*.py`,
    `rigid_sph.py`, `rigid_xpbd_sph.py`)
  - Brush filament simulation (`brush_warp.py`)
  - Analytic chain kinematics and Levenberg-Marquardt IK (`kinematics.py`,
    `chain_ik.py`)
- **Runtime Facade (`simphysica/runtime/`)**: `RigidSimulation`, `SimulationWorld`,
  `PhysicsConfig`, explicit contact pairs (`add_contact_pairs`), snap-fit brick
  constraints (`snap_fit/`), and frame checkpoint/recovery (`checkpoint.py`,
  `recovery.py`).
- **Rendering & Cameras (`simphysica/output/`)**: `TiledCameraViewer`,
  `RendererViewer` (backed by the SimOptica Vulkan 1.4 PBR path tracer), and
  `ViewerUSD` export.

## Renderer dependency

`RendererViewer` loads a built [SimOptica](https://github.com/CSCG-FIT/simoptica)
checkout (its `_bin/Release` directory). Pass `renderer_root=`, set
`SIMOPTICA_ROOT`, or keep the checkout in a directory named `simoptica` next to
this one (for example `third_party/simphysica` and `third_party/simoptica`).
Physics runs without it.
