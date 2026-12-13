"""Versioned, atomic persistence for fixed-structure Newton runtime state."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass, replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import warp as wp

from .config import RigidSimulationConfig
from .types import StateSnapshot

FORMAT_VERSION = 1
_INDEX_FIELDS = (
    "env_ids",
    "body_indices",
    "joint_position_indices",
    "joint_velocity_indices",
    "particle_indices",
    "joint_target_position_indices",
)
_STATE_FIELDS = (
    "body_q",
    "body_qd",
    "joint_q",
    "joint_qd",
    "particle_q",
    "particle_qd",
)
_OPTIONAL_FIELDS = (
    "joint_target_position",
    "joint_target_velocity",
    "joint_force",
    "joint_act",
)
_MODEL_ARRAY_FIELDS = (
    "gravity",
    "body_world",
    "body_mass",
    "body_inertia",
    "body_com",
    "body_flags",
    "body_q",
    "joint_type",
    "joint_enabled",
    "joint_parent",
    "joint_child",
    "joint_world",
    "joint_q_start",
    "joint_qd_start",
    "joint_X_p",
    "joint_X_c",
    "joint_axis",
    "joint_limit_lower",
    "joint_limit_upper",
    "joint_limit_ke",
    "joint_limit_kd",
    "joint_armature",
    "joint_damping",
    "joint_friction",
    "joint_effort_limit",
    "joint_velocity_limit",
    "joint_target_mode",
    "joint_target_ke",
    "joint_target_kd",
    "shape_type",
    "shape_is_solid",
    "shape_body",
    "shape_world",
    "shape_transform",
    "shape_scale",
    "shape_flags",
    "shape_collision_group",
    "shape_collision_radius",
    "shape_margin",
    "shape_gap",
    "shape_material_ke",
    "shape_material_kd",
    "shape_material_kf",
    "shape_material_ka",
    "shape_material_kh",
    "shape_material_mu",
    "shape_material_mu_rolling",
    "shape_material_mu_torsional",
    "shape_material_restitution",
    "shape_contact_pairs",
)


class CheckpointUnsupportedError(RuntimeError):
    """The current solver or model has state this format cannot restore."""


def _frozen_array(
    value: np.ndarray, dtype: np.dtype, shape: tuple[int, ...], name: str
) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype != dtype or array.shape != shape:
        raise ValueError(
            f"{name} must have dtype {dtype} and shape {shape}; got {array.dtype} {array.shape}"
        )
    if np.issubdtype(dtype, np.floating) and not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    contiguous = np.ascontiguousarray(array)
    return np.frombuffer(contiguous.tobytes(), dtype=dtype).reshape(shape)


def _validated_snapshot(snapshot: StateSnapshot) -> StateSnapshot:
    if not isinstance(snapshot, StateSnapshot):
        raise TypeError("snapshot must be a StateSnapshot")
    arrays = {}
    for name in _INDEX_FIELDS:
        value = np.asarray(getattr(snapshot, name))
        arrays[name] = _frozen_array(value, np.dtype("int32"), (value.size,), name)
        if arrays[name].size and (arrays[name] < 0).any():
            raise ValueError(f"{name} must be nonnegative")
        if np.unique(arrays[name]).size != arrays[name].size:
            raise ValueError(f"{name} must contain unique indices")
    if arrays["env_ids"].size == 0:
        raise ValueError("env_ids must not be empty")
    widths = {
        "body_q": (arrays["body_indices"].size, 7),
        "body_qd": (arrays["body_indices"].size, 6),
        "joint_q": (arrays["joint_position_indices"].size,),
        "joint_qd": (arrays["joint_velocity_indices"].size,),
        "particle_q": (arrays["particle_indices"].size, 3),
        "particle_qd": (arrays["particle_indices"].size, 3),
        "joint_target_position": (arrays["joint_target_position_indices"].size,),
        "joint_target_velocity": (arrays["joint_velocity_indices"].size,),
        "joint_force": (arrays["joint_velocity_indices"].size,),
        "joint_act": (arrays["joint_velocity_indices"].size,),
    }
    for name in (*_STATE_FIELDS, *_OPTIONAL_FIELDS):
        value = getattr(snapshot, name)
        arrays[name] = (
            None
            if value is None
            else _frozen_array(value, np.dtype("float32"), widths[name], name)
        )
        if name in _STATE_FIELDS and value is None:
            raise ValueError(f"{name} is required")
    if not isinstance(snapshot.frame, int) or snapshot.frame < 0:
        raise ValueError("frame must be a nonnegative integer")
    if not math.isfinite(snapshot.time) or snapshot.time < 0.0:
        raise ValueError("time must be finite and nonnegative")
    return replace(snapshot, **arrays)


@dataclass(frozen=True)
class SimulationCheckpoint:
    """Owned CPU copy of one complete runtime frame in Newton's xyzw convention."""

    snapshot: StateSnapshot
    model_fingerprint: str
    solver: str
    qacc_warmstart: np.ndarray | None = None

    def __post_init__(self) -> None:
        if len(self.model_fingerprint) != 64 or any(
            ch not in "0123456789abcdef" for ch in self.model_fingerprint
        ):
            raise ValueError("model_fingerprint must be a SHA-256 hex digest")
        if self.solver not in {"xpbd", "rigid"}:
            raise ValueError(f"unsupported checkpoint solver {self.solver!r}")
        if (self.solver == "rigid") != (self.qacc_warmstart is not None):
            raise ValueError(
                "Rigid checkpoints require qacc_warmstart; XPBD checkpoints must omit it"
            )
        object.__setattr__(self, "snapshot", _validated_snapshot(self.snapshot))
        if self.qacc_warmstart is not None:
            warmstart = np.asarray(self.qacc_warmstart)
            object.__setattr__(
                self,
                "qacc_warmstart",
                _frozen_array(
                    warmstart, np.dtype("float32"), warmstart.shape, "qacc_warmstart"
                ),
            )


def _package_version(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def model_fingerprint(model: object, config: RigidSimulationConfig) -> str:
    """Hash the fixed model layout, physical parameters, and runtime configuration."""

    metadata = {
        "config": asdict(config),
        "counts": {
            name: int(getattr(model, name))
            for name in (
                "world_count",
                "body_count",
                "joint_count",
                "joint_coord_count",
                "joint_dof_count",
                "shape_count",
                "particle_count",
            )
        },
        "labels": {
            name: list(getattr(model, name))
            for name in ("body_label", "joint_label", "shape_label")
        },
        "packages": {name: _package_version(name) for name in ("newton", "warp-lang")},
    }
    digest = hashlib.sha256(
        json.dumps(metadata, sort_keys=True, allow_nan=False).encode("utf-8")
    )
    for name in _MODEL_ARRAY_FIELDS:
        value = getattr(model, name, None)
        digest.update(name.encode("ascii"))
        if value is None:
            digest.update(b"missing")
            continue
        array = np.ascontiguousarray(value.numpy())
        digest.update(str(array.shape).encode("ascii"))
        digest.update(array.dtype.str.encode("ascii"))
        digest.update(array.tobytes())
    rigid_attributes = getattr(model, "rigid", None)
    if rigid_attributes is not None:
        for name, value in sorted(vars(rigid_attributes).items()):
            if isinstance(value, wp.array):
                array = np.ascontiguousarray(value.numpy())
                digest.update(f"rigid.{name}".encode("ascii"))
                digest.update(str(array.shape).encode("ascii"))
                digest.update(array.dtype.str.encode("ascii"))
                digest.update(array.tobytes())
    return digest.hexdigest()


def save_checkpoint(checkpoint: SimulationCheckpoint, path: str | Path) -> Path:
    """Atomically save a checkpoint as a pickle-free NPZ file."""

    if not isinstance(checkpoint, SimulationCheckpoint):
        raise TypeError("checkpoint must be a SimulationCheckpoint")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    snapshot = checkpoint.snapshot
    arrays = {
        "format_version": np.asarray(FORMAT_VERSION, dtype=np.int64),
        "model_fingerprint": np.asarray(checkpoint.model_fingerprint),
        "solver": np.asarray(checkpoint.solver),
        "frame": np.asarray(snapshot.frame, dtype=np.int64),
        "time": np.asarray(snapshot.time, dtype=np.float64),
    }
    for name in (*_INDEX_FIELDS, *_STATE_FIELDS, *_OPTIONAL_FIELDS):
        value = getattr(snapshot, name)
        if value is not None:
            arrays[name] = value
    if checkpoint.qacc_warmstart is not None:
        arrays["qacc_warmstart"] = checkpoint.qacc_warmstart
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as output:
            np.savez_compressed(output, **arrays)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return path


def _scalar(data: np.lib.npyio.NpzFile, name: str, dtype: np.dtype):
    value = np.asarray(data[name])
    if value.shape != () or value.dtype != dtype:
        raise ValueError(f"{name} must be a scalar with dtype {dtype}")
    return value.item()


def _text_scalar(data: np.lib.npyio.NpzFile, name: str) -> str:
    value = np.asarray(data[name])
    if value.shape != () or value.dtype.kind != "U":
        raise ValueError(f"{name} must be a Unicode scalar")
    return str(value.item())


def load_checkpoint(path: str | Path) -> SimulationCheckpoint:
    """Read and validate a complete checkpoint without permitting pickle."""

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    try:
        with np.load(path, allow_pickle=False) as data:
            required = {
                "format_version",
                "model_fingerprint",
                "solver",
                "frame",
                "time",
                *_INDEX_FIELDS,
                *_STATE_FIELDS,
            }
            allowed = required | set(_OPTIONAL_FIELDS) | {"qacc_warmstart"}
            missing = required.difference(data.files)
            unknown = set(data.files).difference(allowed)
            if missing or unknown:
                raise ValueError(
                    f"missing fields {sorted(missing)}; unknown fields {sorted(unknown)}"
                )
            version_number = _scalar(data, "format_version", np.dtype("int64"))
            if version_number != FORMAT_VERSION:
                raise ValueError(
                    f"unsupported format version {version_number}; expected {FORMAT_VERSION}"
                )
            values = {
                name: np.asarray(data[name]) if name in data.files else None
                for name in (*_INDEX_FIELDS, *_STATE_FIELDS, *_OPTIONAL_FIELDS)
            }
            snapshot = StateSnapshot(
                **values,
                frame=int(_scalar(data, "frame", np.dtype("int64"))),
                time=float(_scalar(data, "time", np.dtype("float64"))),
            )
            return SimulationCheckpoint(
                snapshot=snapshot,
                model_fingerprint=_text_scalar(data, "model_fingerprint"),
                solver=_text_scalar(data, "solver"),
                qacc_warmstart=np.asarray(data["qacc_warmstart"])
                if "qacc_warmstart" in data.files
                else None,
            )
    except (OSError, TypeError, ValueError, KeyError) as error:
        raise ValueError(f"invalid checkpoint {path}: {error}") from error
