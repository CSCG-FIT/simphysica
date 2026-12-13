"""Frame-boundary checkpointing and process-isolated recovery."""

from __future__ import annotations

import math
import multiprocessing as mp
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Self

from .rigid import RigidSimulation

FrameAction = Callable[[RigidSimulation], None]
SimulationFactory = Callable[[], RigidSimulation]


class CheckpointSession:
    """Run a rigid simulation with an atomic checkpoint every N completed frames.

    Construction restores an existing checkpoint by default, or writes frame 0
    before the first step. The session owns and closes the simulation. Callers
    must route steps through this object for periodic persistence to take effect.
    """

    def __init__(
        self,
        simulation: RigidSimulation,
        checkpoint_path: str | Path,
        *,
        every_frames: int,
        resume: bool = True,
    ) -> None:
        if not isinstance(simulation, RigidSimulation):
            raise TypeError("simulation must be a RigidSimulation")
        if not isinstance(every_frames, int) or every_frames < 1:
            raise ValueError("every_frames must be a positive integer")
        self.simulation = simulation
        self.checkpoint_path = Path(checkpoint_path)
        self.every_frames = every_frames
        self.restored_frame: int | None = None
        self._closed = False
        if self.checkpoint_path.exists():
            if not resume:
                raise FileExistsError(
                    f"checkpoint already exists: {self.checkpoint_path}"
                )
            simulation.load_checkpoint(self.checkpoint_path)
            self.restored_frame = simulation.frame
        else:
            simulation.save_checkpoint(self.checkpoint_path)
        self._last_saved_frame = simulation.frame

    @property
    def frame(self) -> int:
        return self.simulation.frame

    @property
    def time(self) -> float:
        return self.simulation.time

    def save(self) -> Path:
        """Persist the current completed frame, even between intervals."""

        if self._closed:
            raise RuntimeError("checkpoint session is closed")
        path = self.simulation.save_checkpoint(self.checkpoint_path)
        self._last_saved_frame = self.simulation.frame
        return path

    def step(
        self,
        substeps: int = 1,
        *,
        before_substep: Callable[[int], None] | None = None,
    ) -> None:
        """Advance one frame and save when the configured interval has elapsed."""

        if self._closed:
            raise RuntimeError("checkpoint session is closed")
        self.simulation.step(substeps, before_substep=before_substep)
        if self.frame - self._last_saved_frame >= self.every_frames:
            self.save()

    def run_until(
        self,
        target_frame: int,
        *,
        substeps: int = 1,
        before_frame: FrameAction | None = None,
    ) -> None:
        """Run to an absolute frame, applying controls before each actual step."""

        if self._closed:
            raise RuntimeError("checkpoint session is closed")
        if not isinstance(target_frame, int) or target_frame < self.frame:
            raise ValueError("target_frame must be at least the current frame")
        if not isinstance(substeps, int) or substeps < 1:
            raise ValueError("substeps must be a positive integer")
        while self.frame < target_frame:
            if before_frame is not None:
                before_frame(self.simulation)
            self.step(substeps)
        if self._last_saved_frame != self.frame:
            self.save()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self.simulation.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


@dataclass(frozen=True)
class RecoveryResult:
    """Final worker state and the frame restored on its successful attempt."""

    checkpoint_path: Path
    frame: int
    time: float
    restored_frame: int | None
    restarts: int


class CheckpointWorkerError(RuntimeError):
    """A worker raised a regular Python error; retrying would hide the cause."""


class CheckpointWorkerCrashedError(RuntimeError):
    """All allowed restarts ended in abrupt worker termination."""


def _run_worker(
    connection,
    factory: SimulationFactory,
    checkpoint_path: Path,
    every_frames: int,
    target_frame: int,
    substeps: int,
    before_frame: FrameAction | None,
) -> None:
    try:
        simulation = factory()
        try:
            with CheckpointSession(
                simulation, checkpoint_path, every_frames=every_frames
            ) as session:
                session.run_until(
                    target_frame, substeps=substeps, before_frame=before_frame
                )
                result = (session.frame, session.time, session.restored_frame)
        except BaseException:
            simulation.close()
            raise
        connection.send(("ok", result))
    except Exception:  # noqa: BLE001 - forward worker failures to the parent process.
        connection.send(("error", traceback.format_exc()))
    finally:
        connection.close()


def run_supervised(
    factory: SimulationFactory,
    checkpoint_path: str | Path,
    *,
    target_frame: int,
    every_frames: int,
    substeps: int = 1,
    before_frame: FrameAction | None = None,
    max_restarts: int = 3,
    worker_timeout: float | None = None,
) -> RecoveryResult:
    """Restart a crashed child process from its latest complete checkpoint.

    ``factory`` and ``before_frame`` must be importable top-level callables for
    multiprocessing's spawn mode. Ordinary Python errors fail immediately;
    only a worker killed without a result is restarted, up to ``max_restarts``.
    """

    if not callable(factory):
        raise TypeError("factory must be callable")
    if before_frame is not None and not callable(before_frame):
        raise TypeError("before_frame must be callable")
    for name, value, minimum in (
        ("target_frame", target_frame, 0),
        ("every_frames", every_frames, 1),
        ("substeps", substeps, 1),
        ("max_restarts", max_restarts, 0),
    ):
        if not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if worker_timeout is not None and (
        not math.isfinite(worker_timeout) or worker_timeout <= 0.0
    ):
        raise ValueError("worker_timeout must be finite and positive")

    checkpoint_path = Path(checkpoint_path)
    context = mp.get_context("spawn")
    last_exitcode: int | None = None
    for restart in range(max_restarts + 1):
        parent, child = context.Pipe(duplex=False)
        process = context.Process(
            target=_run_worker,
            args=(
                child,
                factory,
                checkpoint_path,
                every_frames,
                target_frame,
                substeps,
                before_frame,
            ),
        )
        try:
            process.start()
        except BaseException:
            parent.close()
            raise
        finally:
            child.close()
        message = None
        deadline = None if worker_timeout is None else time.monotonic() + worker_timeout
        try:
            # Drain the pipe before joining: a large traceback can fill its
            # buffer and prevent the worker from exiting.
            while True:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    break
                if parent.poll(0.05 if remaining is None else min(0.05, remaining)):
                    try:
                        message = parent.recv()
                    except (EOFError, OSError):
                        pass
                    break
                if not process.is_alive():
                    break
            remaining = (
                None if deadline is None else max(0, deadline - time.monotonic())
            )
            process.join(remaining)
        except BaseException:
            if process.is_alive():
                process.terminate()
                process.join()
            raise
        if process.is_alive():
            process.terminate()
            process.join()
        last_exitcode = process.exitcode
        parent.close()
        if message is not None and message[0] == "error":
            raise CheckpointWorkerError(message[1])
        if message is not None and message[0] == "ok" and last_exitcode == 0:
            frame, simulation_time, restored_frame = message[1]
            return RecoveryResult(
                checkpoint_path, frame, simulation_time, restored_frame, restart
            )
    raise CheckpointWorkerCrashedError(
        f"worker terminated {max_restarts + 1} times (last exit code "
        f"{last_exitcode}); latest checkpoint: {checkpoint_path}"
    )
