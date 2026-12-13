# SimPhysica — Agent Guide

SimPhysica (Python package `simphysica`) is the Warp-based physics runtime,
solver library, and renderer/camera facade of RoboShadow.

## Module layout

- `simphysica/runtime/`: Public runtime boundary (`RigidSimulation`,
  `SimulationWorld`, `PhysicsConfig`, `RigidSimulationConfig`,
  `register_physics_attributes`, `add_contact_pairs`, `BrushSimulation`,
  `snap_fit/`, `checkpoint.py`, `recovery.py`).
- `simphysica/solvers/`: Local Warp kernels for rigid compilation and stepping
  (`rigid_compiler.py`, `rigid_solver.py`, `rigid_step.py`, `constraint_*.py`),
  collision (`collision_*.py`, `rigid_broadphase.py`, `rigid_sap.py`,
  `rigid_convex.py`, `rigid_primitive.py`), coupled XPBD (`rigid_xpbd_coupled.py`,
  `xpbd_*.py`), SPH (`sph_*.py`, `rigid_sph.py`, `rigid_xpbd_sph.py`), brush
  (`brush_warp.py`), and kinematics/IK (`kinematics.py`, `chain_ik.py`).
- `simphysica/output/`: Camera and viewer sinks (`TiledCameraViewer`,
  `RendererViewer`, `RealtimeViewerGL`, `build_usd_viewer`).
- `simphysica/util/`: Shared array interop helpers.
- The renderer is the separate SimOptica repository; `simphysica/output/renderer.py`
  loads a built checkout (`renderer_root=`, `SIMOPTICA_ROOT`, or a sibling
  `simoptica` directory).

## Key contracts

- Newton (`newton.ModelBuilder`, `newton.Model`, `newton.State`,
  `newton.Control`, `newton.Mesh`) is used as the scene modeling and I/O layer.
  Rigid physics and collision execute via local Warp kernels; unsupported
  configurations fail closed at construction.
- Custom attributes use the `rigid:*` namespace (`simphysica/runtime/attributes.py`).
- See [docs/rigid_runtime.md](docs/rigid_runtime.md) for runtime invariants
  (CUDA graph capture, contact wrenches, no-slip, block solve, and snap-fit).
- Third-party attributions and licenses live in
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md); preserve SPDX headers on
  Apache-2.0 derived files.
