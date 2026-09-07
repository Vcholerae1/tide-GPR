"""Device-resident storage helpers for wavefield snapshots."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import prod
import torch

# Snapshot storage modes. NONE disables snapshotting.
STORAGE_DEVICE = 0
STORAGE_NONE = 1

# Snapshot payload formats. These are passed to the native TM2D storage path so
# it can distinguish full-precision and bf16-compressed payloads explicitly.
STORAGE_FORMAT_FULL = 0
STORAGE_FORMAT_BF16 = 1


def _normalize_storage_compression(storage_compression: bool | str | None) -> str:
    """Normalize the storage compression setting to a standard string.

    Args:
        storage_compression: The input storage compression setting, which can be
            a boolean, a string, or None.

    Returns:
        A normalized string representing the storage compression mode:
        - "none" for no compression
        - "bf16" for bfloat16 compression

    Raises:
        ValueError: If the input value is not recognized.
    """
    if storage_compression is True:
        return "bf16"
    if storage_compression is False or storage_compression is None:
        return "none"
    if isinstance(storage_compression, str):
        value = storage_compression.strip().lower()
        if value in {"none", "false", "off", "0"}:
            return "none"
        if value in {"bf16", "bfloat16"}:
            return "bf16"
    raise ValueError(
        "storage_compression must be False/True or one of 'none' or 'bf16'."
    )


def _resolve_storage_compression(
    storage_compression: bool | str | None,
    dtype: torch.dtype,
    device: torch.device,
    *,
    context: str,
) -> tuple[str, torch.dtype, int, int]:
    storage_kind = _normalize_storage_compression(storage_compression)
    if storage_kind == "none":
        return storage_kind, dtype, dtype.itemsize, STORAGE_FORMAT_FULL
    if storage_kind == "bf16":
        if dtype != torch.float32:
            raise NotImplementedError(
                f"{context} (BF16 storage) is only supported for float32."
            )
        return storage_kind, torch.bfloat16, 2, STORAGE_FORMAT_BF16
    raise RuntimeError(f"Unsupported storage compression mode: {storage_kind}")


def storage_mode_to_int(storage_mode_str: str) -> int:
    mode = storage_mode_str.lower()
    if mode == "device":
        return STORAGE_DEVICE
    if mode == "none":
        return STORAGE_NONE
    raise ValueError(
        "storage_mode must be 'device', 'none', or 'auto', "
        f"but got {storage_mode_str!r}"
    )


@dataclass(frozen=True, slots=True)
class SnapshotStorageSpec:
    """Resolved snapshot representation shared by Maxwell operators."""

    mode_name: str
    mode: int
    compression: str
    dtype: torch.dtype
    format: int
    num_steps: int
    shot_shape: tuple[int, ...]

    @property
    def shot_numel(self) -> int:
        return prod(self.shot_shape)

    @property
    def shot_bytes(self) -> int:
        if not self.shot_shape:
            return 0
        return self.shot_numel // self.shot_shape[0] * self.dtype.itemsize

    @property
    def history_shape(self) -> tuple[int, ...]:
        return (self.num_steps, *self.shot_shape)


def resolve_snapshot_storage(
    *,
    storage_mode: str,
    storage_compression: bool | str | None,
    dtype: torch.dtype,
    device: torch.device,
    nt: int,
    step_ratio: int,
    shot_shape: tuple[int, ...],
    context: str = "storage_compression",
    enabled: bool = True,
) -> SnapshotStorageSpec:
    """Normalize mode, compression, temporal sampling, and snapshot shape."""

    mode_name = str(storage_mode).lower()
    if not enabled:
        mode_name = "none"
    mode = storage_mode_to_int(mode_name)
    compression, store_dtype, _, storage_format = _resolve_storage_compression(
        storage_compression,
        dtype,
        device,
        context=context,
    )
    resolved_step_ratio = max(1, int(step_ratio))
    num_steps = (int(nt) + resolved_step_ratio - 1) // resolved_step_ratio
    return SnapshotStorageSpec(
        mode_name=mode_name,
        mode=mode,
        compression=compression,
        dtype=store_dtype,
        format=storage_format,
        num_steps=num_steps,
        shot_shape=tuple(int(size) for size in shot_shape),
    )


@dataclass(frozen=True, slots=True)
class SnapshotAllocation:
    device: torch.Tensor
    host: torch.Tensor
    filenames_ptr: int = 0


@dataclass(slots=True)
class SnapshotAllocator:
    """Allocate and retain snapshot buffers for one resolved storage policy."""

    spec: SnapshotStorageSpec
    device: torch.device
    tensors: list[torch.Tensor] = field(default_factory=list)

    def empty(self) -> torch.Tensor:
        return torch.empty(0, device=self.device, dtype=self.spec.dtype)

    def direct(self, enabled: bool) -> torch.Tensor:
        """Allocate device-resident history not managed by staged storage."""

        if not enabled:
            return self.empty()
        shape = self.spec.history_shape
        tensor = torch.empty(shape, device=self.device, dtype=self.spec.dtype)
        self.tensors.append(tensor)
        return tensor

    def group(self, count: int, enabled: bool) -> tuple[torch.Tensor, ...]:
        return tuple(self.direct(enabled) for _ in range(count))

    def allocate(self, enabled: bool) -> SnapshotAllocation:
        empty = self.empty()
        if not enabled or self.spec.mode == STORAGE_NONE:
            self.tensors.extend((empty, empty))
            return SnapshotAllocation(empty, empty)

        device_store = torch.empty(
            self.spec.history_shape,
            device=self.device,
            dtype=self.spec.dtype,
        )
        self.tensors.extend((device_store, empty))
        return SnapshotAllocation(device_store, empty)
