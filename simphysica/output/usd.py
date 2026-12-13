"""OpenUSD output sink.

The output layer is Newton's viewer abstraction: a sink IS a
``newton.viewer.ViewerBase``. The offline OpenUSD sink is ``ViewerUSD``; this
module just centralizes its construction (the ``mkdir`` + constructor that was
copy-pasted across the demos).

Online-render seam: a future ``build_online_viewer(...)`` would return another
``ViewerBase`` subclass (overriding ``apply_forces`` for live input and
``begin_frame``/``end_frame`` to push frames to a renderer). Because the driver
(`solver.driver.run`) and every ``Simulation`` are typed against ``ViewerBase``,
swapping the sink is a one-line change at CLI assembly — no solver changes.
"""

from pathlib import Path

import newton.viewer


def build_usd_viewer(
    output_path,
    *,
    fps: int,
    num_frames: int,
    up_axis: str = "Z",
    scaling: float = 1.0,
    start_frame: int = 0,
) -> newton.viewer.ViewerBase:
    """Construct an offline USD viewer, creating the output directory."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    viewer = newton.viewer.ViewerUSD(
        output_path=str(output_path),
        fps=fps,
        up_axis=up_axis,
        num_frames=num_frames,
        scaling=scaling,
    )
    if start_frame:
        viewer.stage.SetStartTimeCode(start_frame)
    return viewer
