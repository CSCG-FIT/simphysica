# Third-Party Notices

This package incorporates or adapts open-source components under their
respective licenses. All SPDX copyright and license headers on derived files
are retained in place.

- **Newton** (Apache-2.0) — scene modeling, geometry container, and state I/O
  layer; several local Warp collision and articulation kernels in
  `simphysica/solvers/` retain `# SPDX-FileCopyrightText` notices from The Newton
  Developers.
- **MuJoCo-Warp** (Apache-2.0) — portions of the GPU rigid-body dynamics,
  constraint assembly/solve, and convex/primitive collision kernels in
  `simphysica/solvers/` are derived from MuJoCo-Warp under Apache-2.0. License text:
  [simphysica/solvers/LICENSE.MuJoCo-Warp](simphysica/solvers/LICENSE.MuJoCo-Warp).
  MuJoCo and MuJoCo-Warp are not runtime or build-time dependencies.
- **BrickSim** (MIT) — snap-fit assembly and breakage in
  `simphysica/runtime/snap_fit/`. License text:
  [simphysica/runtime/snap_fit/LICENSE.BrickSim](simphysica/runtime/snap_fit/LICENSE.BrickSim).
- **Genesis** (Apache-2.0) — WCSPH fluid solver kernels in `simphysica/solvers/`.
  License text: [simphysica/solvers/GENESIS_LICENSE](simphysica/solvers/GENESIS_LICENSE).
