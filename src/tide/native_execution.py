"""Internal versioned execution descriptors for the native backend."""

from __future__ import annotations

import ctypes
from enum import IntEnum, IntFlag
from typing import Mapping

import torch

NATIVE_ABI_VERSION = 5
BUFFER_SLOT_COUNT = 128
STORAGE_ROLE_COUNT = 16
WORKSPACE_SLOT_COUNT = 32


class NativeDimension(IntEnum):
    TM2D = 2
    EM3D = 3


class NativeOperation(IntEnum):
    FORWARD = 0
    VJP = 1
    JVP = 2
    SECOND_VJP = 3
    PREPARE_MATERIAL = 4
    PREPARE_BORN_MATERIAL = 5
    PREPARE_SOURCE = 6
    SOURCE_VJP = 7


class NativeDevice(IntEnum):
    CPU = 0
    CUDA = 1


class NativeScalar(IntEnum):
    FLOAT32 = 0
    FLOAT64 = 1


class NativePlanFlag(IntFlag):
    CA_BATCHED = 1 << 0
    CB_BATCHED = 1 << 1
    CQ_BATCHED = 1 << 2
    HAS_DISPERSION = 1 << 3
    CA_REQUIRES_GRAD = 1 << 4
    CB_REQUIRES_GRAD = 1 << 5
    PHYSICAL_SNAPSHOTS = 1 << 6
    ZERO_GRAD_ON_ENTRY = 1 << 7
    DCA_REQUIRES_GRAD = 1 << 8
    DCB_REQUIRES_GRAD = 1 << 9
    STORE_EY = 1 << 10
    STORE_CURL_H = 1 << 11
    REUSE_BACKGROUND = 1 << 12
    CAPTURE_BACKGROUND_ADJOINT = 1 << 13
    REUSE_BACKGROUND_ADJOINT = 1 << 14
    STORE_ELECTRIC = 1 << 15
    STORE_CURL = 1 << 16


class NativePlanConfig(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("struct_size", ctypes.c_uint32),
        ("dimension", ctypes.c_int32),
        ("operation", ctypes.c_int32),
        ("device_type", ctypes.c_int32),
        ("scalar_type", ctypes.c_int32),
        ("stencil", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
        ("nt", ctypes.c_int64),
        ("n_shots", ctypes.c_int64),
        ("nz", ctypes.c_int64),
        ("ny", ctypes.c_int64),
        ("nx", ctypes.c_int64),
        ("n_sources_per_shot", ctypes.c_int64),
        ("n_receivers_per_shot", ctypes.c_int64),
        ("step_ratio", ctypes.c_int64),
        ("start_t", ctypes.c_int64),
        ("n_poles", ctypes.c_int64),
        ("background_n_shots", ctypes.c_int64),
        ("n_threads", ctypes.c_int64),
        ("device_index", ctypes.c_int64),
        ("source_component", ctypes.c_int64),
        ("receiver_component", ctypes.c_int64),
        ("pml", ctypes.c_int64 * 6),
        ("reciprocal_spacing", ctypes.c_double * 3),
        ("dt", ctypes.c_double),
        ("model_numel", ctypes.c_int64),
        ("source_scale", ctypes.c_double),
    ]


class NativeBufferSet(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("struct_size", ctypes.c_uint32),
        ("slots", ctypes.c_void_p * BUFFER_SLOT_COUNT),
    ]


class NativeStorage(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("struct_size", ctypes.c_uint32),
        ("format", ctypes.c_int32),
        ("role_count", ctypes.c_uint32),
        ("shot_bytes", ctypes.c_int64),
        ("roles", ctypes.c_void_p * STORAGE_ROLE_COUNT),
    ]


class NativeWorkspace(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("struct_size", ctypes.c_uint32),
        ("slot_count", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("stream", ctypes.c_void_p),
        ("slots", ctypes.c_void_p * WORKSPACE_SLOT_COUNT),
        ("slot_bytes", ctypes.c_uint64 * WORKSPACE_SLOT_COUNT),
    ]


class NativeWorkspaceRequirements(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("struct_size", ctypes.c_uint32),
        ("slot_count", ctypes.c_uint32),
        ("alignment", ctypes.c_uint32),
        ("slot_bytes", ctypes.c_uint64 * WORKSPACE_SLOT_COUNT),
    ]


class NativePreprocessBuffer(IntEnum):
    EPSILON = 0
    SIGMA = 1
    MU = 2
    CA = 3
    CB = 4
    CQ = 5
    D_EPSILON = 6
    D_SIGMA = 7
    DCA = 8
    DCB = 9
    SOURCE = 10
    SOURCE_INDEX = 11
    SOURCE_TERM = 12
    GRAD_SOURCE_TERM = 13
    GRAD_SOURCE = 14
    GRAD_EPSILON = 15
    GRAD_SIGMA = 16


class TM2DBuffer(IntEnum):
    CA = 0
    CB = 1
    CQ = 2
    SOURCE = 3
    GRAD_RECEIVER = 4
    EY = 5
    HX = 6
    HZ = 7
    MEMORY_EY_X = 8
    MEMORY_EY_Z = 9
    MEMORY_HX_Z = 10
    MEMORY_HZ_X = 11
    DEBYE_A = 12
    DEBYE_B = 13
    DEBYE_CP = 14
    POLARIZATION = 15
    EY_PREVIOUS = 16
    RECEIVER = 17
    CPML_AY = 18
    CPML_BY = 19
    CPML_AYH = 20
    CPML_BYH = 21
    CPML_AX = 22
    CPML_BX = 23
    CPML_AXH = 24
    CPML_BXH = 25
    CPML_KY = 26
    CPML_KYH = 27
    CPML_KX = 28
    CPML_KXH = 29
    SOURCE_INDEX = 30
    RECEIVER_INDEX = 31
    LAMBDA_EY = 32
    LAMBDA_HX = 33
    LAMBDA_HZ = 34
    MEMORY_LAMBDA_EY_X = 35
    MEMORY_LAMBDA_EY_Z = 36
    MEMORY_LAMBDA_HX_Z = 37
    MEMORY_LAMBDA_HZ_X = 38
    GRAD_SOURCE = 39
    GRAD_CA = 40
    GRAD_CB = 41
    DCA = 42
    DCB = 43
    D_SOURCE = 44
    D_EY = 45
    D_HX = 46
    D_HZ = 47
    D_MEMORY_EY_X = 48
    D_MEMORY_EY_Z = 49
    D_MEMORY_HX_Z = 50
    D_MEMORY_HZ_X = 51
    D_RECEIVER = 52
    BACKGROUND_RECEIVER = 53
    GRAD_BACKGROUND_RECEIVER = 54
    GRAD_BACKGROUND_SOURCE = 55
    GRAD_DCA = 56
    GRAD_DCB = 57
    ETA_EY = 58
    ETA_HX = 59
    ETA_HZ = 60
    MEMORY_ETA_EY_X = 61
    MEMORY_ETA_EY_Z = 62
    MEMORY_ETA_HX_Z = 63
    MEMORY_ETA_HZ_X = 64


class TM2DStorageRole(IntEnum):
    EY = 0
    CURL_H = 1
    DIRECT_EY = 2
    DIRECT_CURL_H = 3
    LAMBDA_EY = 4


class TM2DWorkspaceRole(IntEnum):
    ADJOINT_MEMORY = 0
    GRAD_CA_PER_SHOT = 1
    GRAD_CB_PER_SHOT = 2
    GRAD_DCA_PER_SHOT = 3
    GRAD_DCB_PER_SHOT = 4
    WORK_X = 5
    WORK_Z = 6
    ETA_SOURCE_OLD = 7
    WORK_ETA_X = 8
    WORK_ETA_Z = 9


class EM3DBuffer(IntEnum):
    CA = 0
    CB = 1
    CQ = 2
    SOURCE = 3
    GRAD_RECEIVER = 4
    EX = 5
    EY = 6
    EZ = 7
    HX = 8
    HY = 9
    HZ = 10
    MEMORY_HZ_Y = 11
    MEMORY_HY_Z = 12
    MEMORY_HX_Z = 13
    MEMORY_HZ_X = 14
    MEMORY_HY_X = 15
    MEMORY_HX_Y = 16
    MEMORY_EY_Z = 17
    MEMORY_EZ_Y = 18
    MEMORY_EZ_X = 19
    MEMORY_EX_Z = 20
    MEMORY_EX_Y = 21
    MEMORY_EY_X = 22
    DEBYE_A = 23
    DEBYE_B = 24
    DEBYE_CP = 25
    POLARIZATION_EX = 26
    POLARIZATION_EY = 27
    POLARIZATION_EZ = 28
    EX_PREVIOUS = 29
    EY_PREVIOUS = 30
    EZ_PREVIOUS = 31
    RECEIVER = 32
    CPML_AZ = 33
    CPML_BZ = 34
    CPML_AZH = 35
    CPML_BZH = 36
    CPML_AY = 37
    CPML_BY = 38
    CPML_AYH = 39
    CPML_BYH = 40
    CPML_AX = 41
    CPML_BX = 42
    CPML_AXH = 43
    CPML_BXH = 44
    CPML_KZ = 45
    CPML_KZH = 46
    CPML_KY = 47
    CPML_KYH = 48
    CPML_KX = 49
    CPML_KXH = 50
    SOURCE_INDEX = 51
    RECEIVER_INDEX = 52
    LAMBDA_EX = 53
    LAMBDA_EY = 54
    LAMBDA_EZ = 55
    LAMBDA_HX = 56
    LAMBDA_HY = 57
    LAMBDA_HZ = 58
    MEMORY_LAMBDA_EY_Z = 59
    MEMORY_LAMBDA_EZ_Y = 60
    MEMORY_LAMBDA_EZ_X = 61
    MEMORY_LAMBDA_EX_Z = 62
    MEMORY_LAMBDA_EX_Y = 63
    MEMORY_LAMBDA_EY_X = 64
    MEMORY_LAMBDA_HZ_Y = 65
    MEMORY_LAMBDA_HY_Z = 66
    MEMORY_LAMBDA_HX_Z = 67
    MEMORY_LAMBDA_HZ_X = 68
    MEMORY_LAMBDA_HY_X = 69
    MEMORY_LAMBDA_HX_Y = 70
    GRAD_SOURCE = 71
    GRAD_CA = 72
    GRAD_CB = 73
    DCA = 74
    DCB = 75
    D_SOURCE = 76
    D_EX = 77
    D_EY = 78
    D_EZ = 79
    D_HX = 80
    D_HY = 81
    D_HZ = 82
    D_MEMORY_HZ_Y = 83
    D_MEMORY_HY_Z = 84
    D_MEMORY_HX_Z = 85
    D_MEMORY_HZ_X = 86
    D_MEMORY_HY_X = 87
    D_MEMORY_HX_Y = 88
    D_MEMORY_EY_Z = 89
    D_MEMORY_EZ_Y = 90
    D_MEMORY_EZ_X = 91
    D_MEMORY_EX_Z = 92
    D_MEMORY_EX_Y = 93
    D_MEMORY_EY_X = 94
    D_RECEIVER = 95
    BACKGROUND_RECEIVER = 96
    GRAD_BACKGROUND_SOURCE = 97
    GRAD_D_SOURCE = 98
    GRAD_DCA = 99
    GRAD_DCB = 100
    ETA_EX = 101
    ETA_EY = 102
    ETA_EZ = 103
    ETA_HX = 104
    ETA_HY = 105
    ETA_HZ = 106
    MEMORY_ETA_EY_Z = 107
    MEMORY_ETA_EZ_Y = 108
    MEMORY_ETA_EZ_X = 109
    MEMORY_ETA_EX_Z = 110
    MEMORY_ETA_EX_Y = 111
    MEMORY_ETA_EY_X = 112
    MEMORY_ETA_HZ_Y = 113
    MEMORY_ETA_HY_Z = 114
    MEMORY_ETA_HX_Z = 115
    MEMORY_ETA_HZ_X = 116
    MEMORY_ETA_HY_X = 117
    MEMORY_ETA_HX_Y = 118


class EM3DStorageRole(IntEnum):
    EX = 0
    EY = 1
    EZ = 2
    CURL_X = 3
    CURL_Y = 4
    CURL_Z = 5
    D_EX = 6
    D_EY = 7
    D_EZ = 8
    D_CURL_X = 9
    D_CURL_Y = 10
    D_CURL_Z = 11


class EM3DWorkspaceRole(IntEnum):
    ADJOINT_MEMORY = 0
    GRAD_CA_PER_SHOT = 1
    GRAD_CB_PER_SHOT = 2
    GRAD_DCA_PER_SHOT = 3
    GRAD_DCB_PER_SHOT = 4
    ETA_SOURCE_EX = 5
    ETA_SOURCE_EY = 6
    ETA_SOURCE_EZ = 7


def _tensor_ptr(value: torch.Tensor | int | None) -> int:
    if value is None:
        return 0
    if isinstance(value, torch.Tensor):
        return value.data_ptr() if value.numel() else 0
    return int(value)


def make_native_buffer_set(
    values: Mapping[IntEnum | int, torch.Tensor | int | None],
) -> NativeBufferSet:
    result = NativeBufferSet()
    result.abi_version = NATIVE_ABI_VERSION
    result.struct_size = ctypes.sizeof(NativeBufferSet)
    for role, value in values.items():
        result.slots[int(role)] = _tensor_ptr(value)
    return result


def make_native_storage(
    values: Mapping[IntEnum | int, torch.Tensor | int | None],
    *,
    storage_format: int,
    shot_bytes: int,
) -> NativeStorage:
    result = NativeStorage()
    result.abi_version = NATIVE_ABI_VERSION
    result.struct_size = ctypes.sizeof(NativeStorage)
    result.format = int(storage_format)
    result.role_count = max((int(role) for role in values), default=-1) + 1
    result.shot_bytes = int(shot_bytes)
    for role, value in values.items():
        result.roles[int(role)] = _tensor_ptr(value)
    return result


def make_native_workspace(
    values: Mapping[IntEnum | int, torch.Tensor | int | None],
    *,
    stream: int = 0,
) -> NativeWorkspace:
    result = NativeWorkspace()
    result.abi_version = NATIVE_ABI_VERSION
    result.struct_size = ctypes.sizeof(NativeWorkspace)
    result.slot_count = max((int(role) for role in values), default=-1) + 1
    result.stream = int(stream)
    for role, value in values.items():
        index = int(role)
        result.slots[index] = _tensor_ptr(value)
        if isinstance(value, torch.Tensor):
            result.slot_bytes[index] = value.numel() * value.element_size()
    return result


_ABI_CONFIGURED = False


def _configure_abi() -> ctypes.CDLL:
    global _ABI_CONFIGURED
    from . import backend_utils

    dll = backend_utils.get_dll()
    if _ABI_CONFIGURED:
        return dll
    dll.tide_native_abi_version.argtypes = []
    dll.tide_native_abi_version.restype = ctypes.c_uint32
    dll.tide_native_plan_config_size.argtypes = []
    dll.tide_native_plan_config_size.restype = ctypes.c_size_t
    dll.tide_native_buffer_set_size.argtypes = []
    dll.tide_native_buffer_set_size.restype = ctypes.c_size_t
    dll.tide_native_storage_size.argtypes = []
    dll.tide_native_storage_size.restype = ctypes.c_size_t
    dll.tide_native_workspace_size.argtypes = []
    dll.tide_native_workspace_size.restype = ctypes.c_size_t
    dll.tide_native_workspace_requirements_size.argtypes = []
    dll.tide_native_workspace_requirements_size.restype = ctypes.c_size_t
    dll.tide_native_plan_create.argtypes = [
        ctypes.POINTER(NativePlanConfig),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    dll.tide_native_plan_create.restype = ctypes.c_int
    dll.tide_native_plan_destroy.argtypes = [ctypes.c_void_p]
    dll.tide_native_plan_destroy.restype = None
    dll.tide_native_plan_get_config.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(NativePlanConfig),
    ]
    dll.tide_native_plan_get_config.restype = ctypes.c_int
    dll.tide_native_workspace_requirements.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(NativeWorkspaceRequirements),
    ]
    dll.tide_native_workspace_requirements.restype = ctypes.c_int
    dll.tide_native_execute_forward.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(NativeBufferSet),
        ctypes.POINTER(NativeStorage),
        ctypes.POINTER(NativeWorkspace),
    ]
    dll.tide_native_execute_forward.restype = ctypes.c_int
    dll.tide_native_execute_vjp.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(NativeBufferSet),
        ctypes.POINTER(NativeStorage),
        ctypes.POINTER(NativeWorkspace),
    ]
    dll.tide_native_execute_vjp.restype = ctypes.c_int
    dll.tide_native_status_string.argtypes = [ctypes.c_int]
    dll.tide_native_status_string.restype = ctypes.c_char_p

    native_sizes = (
        dll.tide_native_plan_config_size(),
        dll.tide_native_buffer_set_size(),
        dll.tide_native_storage_size(),
        dll.tide_native_workspace_size(),
        dll.tide_native_workspace_requirements_size(),
    )
    python_sizes = (
        ctypes.sizeof(NativePlanConfig),
        ctypes.sizeof(NativeBufferSet),
        ctypes.sizeof(NativeStorage),
        ctypes.sizeof(NativeWorkspace),
        ctypes.sizeof(NativeWorkspaceRequirements),
    )
    if (
        dll.tide_native_abi_version() != NATIVE_ABI_VERSION
        or native_sizes != python_sizes
    ):
        raise RuntimeError(
            "Native execution ABI mismatch: "
            f"native version/sizes={(dll.tide_native_abi_version(), native_sizes)}, "
            f"Python version/sizes={(NATIVE_ABI_VERSION, python_sizes)}."
        )
    _ABI_CONFIGURED = True
    return dll


def _raise_status(dll: ctypes.CDLL, status: int, action: str) -> None:
    if status == 0:
        return
    message = dll.tide_native_status_string(status)
    detail = message.decode("utf-8", errors="replace") if message else "unknown error"
    raise RuntimeError(f"Native {action} failed: {detail} (status={status}).")


class NativeExecutionPlan:
    """Own an immutable native plan handle for one compiled execution shape."""

    __slots__ = ("_dll", "_handle", "config")

    def __init__(self, config: NativePlanConfig) -> None:
        dll = _configure_abi()
        handle = ctypes.c_void_p()
        status = dll.tide_native_plan_create(ctypes.byref(config), ctypes.byref(handle))
        _raise_status(dll, status, "plan creation")
        if not handle.value:
            raise RuntimeError("Native plan creation returned a null handle.")
        self._dll = dll
        self._handle = handle
        self.config = config

    @property
    def handle(self) -> int:
        if not self._handle.value:
            raise RuntimeError("Native execution plan is closed.")
        return int(self._handle.value)

    def workspace_requirements(self) -> tuple[int, tuple[int, ...]]:
        result = NativeWorkspaceRequirements()
        result.abi_version = NATIVE_ABI_VERSION
        result.struct_size = ctypes.sizeof(NativeWorkspaceRequirements)
        status = self._dll.tide_native_workspace_requirements(
            self._handle, ctypes.byref(result)
        )
        _raise_status(self._dll, status, "workspace query")
        return result.alignment, tuple(result.slot_bytes[: result.slot_count])

    def execute_forward(
        self,
        buffers: NativeBufferSet,
        storage: NativeStorage | None = None,
        workspace: NativeWorkspace | None = None,
    ) -> None:
        status = self._dll.tide_native_execute_forward(
            self._handle,
            ctypes.byref(buffers),
            ctypes.byref(storage) if storage is not None else None,
            ctypes.byref(workspace) if workspace is not None else None,
        )
        _raise_status(self._dll, status, "forward execution")

    def execute_vjp(
        self,
        buffers: NativeBufferSet,
        storage: NativeStorage,
        workspace: NativeWorkspace,
    ) -> None:
        status = self._dll.tide_native_execute_vjp(
            self._handle,
            ctypes.byref(buffers),
            ctypes.byref(storage),
            ctypes.byref(workspace),
        )
        _raise_status(self._dll, status, "VJP execution")

    def close(self) -> None:
        if self._handle.value:
            self._dll.tide_native_plan_destroy(self._handle)
            self._handle = ctypes.c_void_p()

    def __enter__(self) -> NativeExecutionPlan:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()

    def __del__(self) -> None:
        handle = getattr(self, "_handle", None)
        dll = getattr(self, "_dll", None)
        if handle is not None and handle.value and dll is not None:
            dll.tide_native_plan_destroy(handle)


def make_plan_config(
    *,
    dimension: NativeDimension,
    operation: NativeOperation,
    device: torch.device,
    dtype: torch.dtype,
    stencil: int,
    nt: int,
    n_shots: int,
    spatial_shape: tuple[int, ...],
    n_sources_per_shot: int,
    n_receivers_per_shot: int,
    step_ratio: int,
    start_t: int,
    pml: tuple[int, ...],
    reciprocal_spacing: tuple[float, ...],
    dt: float,
    flags: NativePlanFlag = NativePlanFlag(0),
    n_poles: int = 0,
    background_n_shots: int = 0,
    n_threads: int = 0,
    source_component: int = 1,
    receiver_component: int = 1,
    model_numel: int = 0,
    source_scale: float = 0.0,
) -> NativePlanConfig:
    if dtype == torch.float32:
        scalar_type = NativeScalar.FLOAT32
    elif dtype == torch.float64:
        scalar_type = NativeScalar.FLOAT64
    else:
        raise TypeError(f"Native execution supports float32 and float64, got {dtype}.")
    if len(spatial_shape) == 2:
        nz, ny, nx = 1, *spatial_shape
    elif len(spatial_shape) == 3:
        nz, ny, nx = spatial_shape
    else:
        raise ValueError("spatial_shape must contain two or three dimensions.")

    config = NativePlanConfig()
    config.abi_version = NATIVE_ABI_VERSION
    config.struct_size = ctypes.sizeof(NativePlanConfig)
    config.dimension = int(dimension)
    config.operation = int(operation)
    config.device_type = int(
        NativeDevice.CUDA if device.type == "cuda" else NativeDevice.CPU
    )
    config.scalar_type = int(scalar_type)
    config.stencil = int(stencil)
    config.flags = int(flags)
    config.nt = int(nt)
    config.n_shots = int(n_shots)
    config.nz = int(nz)
    config.ny = int(ny)
    config.nx = int(nx)
    config.n_sources_per_shot = int(n_sources_per_shot)
    config.n_receivers_per_shot = int(n_receivers_per_shot)
    config.step_ratio = int(step_ratio)
    config.start_t = int(start_t)
    config.n_poles = int(n_poles)
    config.background_n_shots = int(background_n_shots)
    config.n_threads = int(n_threads)
    config.device_index = int(device.index or 0)
    config.source_component = int(source_component)
    config.receiver_component = int(receiver_component)
    for index, value in enumerate(pml):
        config.pml[index] = int(value)
    for index, value in enumerate(reciprocal_spacing):
        config.reciprocal_spacing[index] = float(value)
    config.dt = float(dt)
    config.model_numel = int(model_numel)
    config.source_scale = float(source_scale)
    return config


def _execute_preprocess(
    *,
    dimension: NativeDimension,
    operation: NativeOperation,
    stencil: int,
    reference: torch.Tensor,
    buffers: Mapping[NativePreprocessBuffer, torch.Tensor | None],
    stream: int,
    model_numel: int,
    dt: float,
    nt: int = 0,
    n_shots: int = 1,
    n_sources_per_shot: int = 0,
    source_scale: float = 0.0,
    flags: NativePlanFlag = NativePlanFlag(0),
) -> None:
    spatial_shape = (
        (1, model_numel) if dimension == NativeDimension.TM2D else (1, 1, model_numel)
    )
    config = make_plan_config(
        dimension=dimension,
        operation=operation,
        device=reference.device,
        dtype=reference.dtype,
        stencil=stencil,
        nt=nt,
        n_shots=n_shots,
        spatial_shape=spatial_shape,
        n_sources_per_shot=n_sources_per_shot,
        n_receivers_per_shot=0,
        step_ratio=1,
        start_t=0,
        pml=(0, 0, 0, 0, 0, 0),
        reciprocal_spacing=(0.0, 0.0, 0.0),
        dt=dt,
        flags=flags,
        model_numel=model_numel,
        source_scale=source_scale,
    )
    native_buffers = make_native_buffer_set(buffers)
    native_workspace = make_native_workspace({}, stream=stream)
    with NativeExecutionPlan(config) as plan:
        plan.execute_forward(native_buffers, workspace=native_workspace)


def native_prepare_material(
    *,
    dimension: NativeDimension,
    stencil: int,
    epsilon: torch.Tensor,
    sigma: torch.Tensor,
    mu: torch.Tensor,
    ca: torch.Tensor,
    cb: torch.Tensor,
    cq: torch.Tensor,
    dt: float,
    stream: int,
) -> None:
    _execute_preprocess(
        dimension=dimension,
        operation=NativeOperation.PREPARE_MATERIAL,
        stencil=stencil,
        reference=epsilon,
        buffers={
            NativePreprocessBuffer.EPSILON: epsilon,
            NativePreprocessBuffer.SIGMA: sigma,
            NativePreprocessBuffer.MU: mu,
            NativePreprocessBuffer.CA: ca,
            NativePreprocessBuffer.CB: cb,
            NativePreprocessBuffer.CQ: cq,
        },
        stream=stream,
        model_numel=epsilon.numel(),
        dt=dt,
    )


def native_prepare_born_material(
    *,
    dimension: NativeDimension,
    stencil: int,
    epsilon: torch.Tensor,
    sigma: torch.Tensor,
    mu: torch.Tensor,
    depsilon: torch.Tensor,
    dsigma: torch.Tensor,
    ca: torch.Tensor,
    cb: torch.Tensor,
    cq: torch.Tensor,
    dca: torch.Tensor,
    dcb: torch.Tensor,
    dt: float,
    stream: int,
) -> None:
    _execute_preprocess(
        dimension=dimension,
        operation=NativeOperation.PREPARE_BORN_MATERIAL,
        stencil=stencil,
        reference=epsilon,
        buffers={
            NativePreprocessBuffer.EPSILON: epsilon,
            NativePreprocessBuffer.SIGMA: sigma,
            NativePreprocessBuffer.MU: mu,
            NativePreprocessBuffer.D_EPSILON: depsilon,
            NativePreprocessBuffer.D_SIGMA: dsigma,
            NativePreprocessBuffer.CA: ca,
            NativePreprocessBuffer.CB: cb,
            NativePreprocessBuffer.CQ: cq,
            NativePreprocessBuffer.DCA: dca,
            NativePreprocessBuffer.DCB: dcb,
        },
        stream=stream,
        model_numel=epsilon.numel(),
        dt=dt,
    )


def native_prepare_source(
    *,
    dimension: NativeDimension,
    stencil: int,
    source: torch.Tensor,
    cb: torch.Tensor,
    source_index: torch.Tensor,
    source_term: torch.Tensor,
    source_scale: float,
    nt: int,
    n_shots: int,
    n_sources_per_shot: int,
    model_numel: int,
    cb_batched: bool,
    stream: int,
) -> None:
    flags = NativePlanFlag.CB_BATCHED if cb_batched else NativePlanFlag(0)
    _execute_preprocess(
        dimension=dimension,
        operation=NativeOperation.PREPARE_SOURCE,
        stencil=stencil,
        reference=source,
        buffers={
            NativePreprocessBuffer.SOURCE: source,
            NativePreprocessBuffer.CB: cb,
            NativePreprocessBuffer.SOURCE_INDEX: source_index,
            NativePreprocessBuffer.SOURCE_TERM: source_term,
        },
        stream=stream,
        model_numel=model_numel,
        dt=0.0,
        nt=nt,
        n_shots=n_shots,
        n_sources_per_shot=n_sources_per_shot,
        source_scale=source_scale,
        flags=flags,
    )


def native_source_vjp(
    *,
    dimension: NativeDimension,
    stencil: int,
    source: torch.Tensor,
    cb: torch.Tensor,
    source_index: torch.Tensor,
    grad_source_term: torch.Tensor,
    grad_source: torch.Tensor | None,
    grad_epsilon: torch.Tensor | None,
    grad_sigma: torch.Tensor | None,
    source_scale: float,
    dt: float,
    nt: int,
    n_shots: int,
    n_sources_per_shot: int,
    model_numel: int,
    cb_batched: bool,
    epsilon_requires_grad: bool,
    sigma_requires_grad: bool,
    stream: int,
) -> None:
    flags = NativePlanFlag(0)
    if cb_batched:
        flags |= NativePlanFlag.CB_BATCHED
    if epsilon_requires_grad:
        flags |= NativePlanFlag.CA_REQUIRES_GRAD
    if sigma_requires_grad:
        flags |= NativePlanFlag.CB_REQUIRES_GRAD
    _execute_preprocess(
        dimension=dimension,
        operation=NativeOperation.SOURCE_VJP,
        stencil=stencil,
        reference=source,
        buffers={
            NativePreprocessBuffer.SOURCE: source,
            NativePreprocessBuffer.CB: cb,
            NativePreprocessBuffer.SOURCE_INDEX: source_index,
            NativePreprocessBuffer.GRAD_SOURCE_TERM: grad_source_term,
            NativePreprocessBuffer.GRAD_SOURCE: grad_source,
            NativePreprocessBuffer.GRAD_EPSILON: grad_epsilon,
            NativePreprocessBuffer.GRAD_SIGMA: grad_sigma,
        },
        stream=stream,
        model_numel=model_numel,
        dt=dt,
        nt=nt,
        n_shots=n_shots,
        n_sources_per_shot=n_sources_per_shot,
        source_scale=source_scale,
        flags=flags,
    )
