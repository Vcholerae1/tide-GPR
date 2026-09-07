from __future__ import annotations

import pytest
import tide
import torch
from contextlib import nullcontext
from numerical_utils import cosine_similarity, make_tm2d_example, relative_l2
from tide.maxwell.tm2d_helpers import _make_tm_storage_streams
from tide.native_execution import (
    EM3DStorageRole,
    EM3DWorkspaceRole,
    NATIVE_ABI_VERSION,
    NativeDimension,
    NativeExecutionPlan,
    NativeOperation,
    NativePlanFlag,
    make_plan_config,
    make_native_storage,
)
from tide.storage import STORAGE_DEVICE, SnapshotAllocator, resolve_snapshot_storage

# --- test_maxwell_storage.py ---


def test_snapshot_storage_resolver_normalizes_shape_and_sampling():
    spec = resolve_snapshot_storage(
        storage_mode="device",
        storage_compression=False,
        dtype=torch.float64,
        device=torch.device("cpu"),
        nt=9,
        step_ratio=2,
        shot_shape=(3, 4, 5),
    )

    assert spec.mode == STORAGE_DEVICE
    assert spec.num_steps == 5
    assert spec.history_shape == (5, 3, 4, 5)
    assert spec.shot_bytes == 4 * 5 * torch.float64.itemsize


def test_snapshot_allocator_allocates_enabled_groups_and_shared_empty_tensors():
    spec = resolve_snapshot_storage(
        storage_mode="device",
        storage_compression=False,
        dtype=torch.float32,
        device=torch.device("cpu"),
        nt=7,
        step_ratio=3,
        shot_shape=(2, 4, 5),
    )
    allocator = SnapshotAllocator(spec, torch.device("cpu"))

    enabled = allocator.group(2, True)
    disabled = allocator.group(2, False)

    assert all(tensor.shape == (3, 2, 4, 5) for tensor in enabled)
    assert all(tensor.numel() == 0 for tensor in disabled)


def test_native_plan_abi_round_trip_and_workspace_query():
    config = make_plan_config(
        dimension=NativeDimension.TM2D,
        operation=NativeOperation.VJP,
        device=torch.device("cpu"),
        dtype=torch.float32,
        stencil=4,
        nt=8,
        n_shots=2,
        spatial_shape=(4, 5),
        n_sources_per_shot=1,
        n_receivers_per_shot=3,
        step_ratio=1,
        start_t=8,
        pml=(1, 1, 3, 4),
        reciprocal_spacing=(2.0, 4.0),
        dt=1.0e-3,
        flags=(NativePlanFlag.CA_REQUIRES_GRAD | NativePlanFlag.CB_REQUIRES_GRAD),
    )

    with NativeExecutionPlan(config) as plan:
        assert plan.handle != 0
        alignment, slot_bytes = plan.workspace_requirements()

    assert alignment == 64
    assert slot_bytes == (640, 160, 160)
    with pytest.raises(RuntimeError, match="closed"):
        _ = plan.handle


def test_em3d_native_plan_reports_per_shot_gradient_workspace():
    config = make_plan_config(
        dimension=NativeDimension.EM3D,
        operation=NativeOperation.VJP,
        device=torch.device("cpu"),
        dtype=torch.float32,
        stencil=4,
        nt=8,
        n_shots=2,
        spatial_shape=(3, 4, 5),
        n_sources_per_shot=1,
        n_receivers_per_shot=3,
        step_ratio=1,
        start_t=8,
        pml=(1, 1, 1, 2, 3, 4),
        reciprocal_spacing=(2.0, 3.0, 4.0),
        dt=1.0e-3,
        flags=NativePlanFlag.CA_REQUIRES_GRAD,
    )

    with NativeExecutionPlan(config) as plan:
        alignment, slot_bytes = plan.workspace_requirements()

    assert alignment == 64
    assert slot_bytes == (6 * 480, 480, 0)


@pytest.mark.parametrize(
    ("operation", "device", "scratch_fields"),
    [
        (NativeOperation.JVP, torch.device("cpu"), 6),
        (NativeOperation.JVP, torch.device("cuda"), 12),
        (NativeOperation.SECOND_VJP, torch.device("cpu"), 6),
        (NativeOperation.SECOND_VJP, torch.device("cuda"), 24),
    ],
)
def test_em3d_born_plan_reports_owned_scratch_workspace(
    operation: NativeOperation, device: torch.device, scratch_fields: int
) -> None:
    field_bytes = 2 * 3 * 4 * 5 * torch.float32.itemsize
    flags = (
        NativePlanFlag.CA_REQUIRES_GRAD
        | NativePlanFlag.CB_REQUIRES_GRAD
        | NativePlanFlag.DCA_REQUIRES_GRAD
        | NativePlanFlag.DCB_REQUIRES_GRAD
    )
    config = make_plan_config(
        dimension=NativeDimension.EM3D,
        operation=operation,
        device=device,
        dtype=torch.float32,
        stencil=4,
        nt=8,
        n_shots=2,
        spatial_shape=(3, 4, 5),
        n_sources_per_shot=1,
        n_receivers_per_shot=3,
        step_ratio=1,
        start_t=8,
        pml=(1, 1, 1, 2, 3, 4),
        reciprocal_spacing=(2.0, 3.0, 4.0),
        dt=1.0e-3,
        flags=flags,
    )

    with NativeExecutionPlan(config) as plan:
        alignment, slot_bytes = plan.workspace_requirements()

    assert alignment == 64
    assert slot_bytes[int(EM3DWorkspaceRole.ADJOINT_MEMORY)] == (
        scratch_fields * field_bytes
    )
    if operation == NativeOperation.JVP:
        assert slot_bytes == (
            scratch_fields * field_bytes,
            0,
            0,
            field_bytes if device.type == "cpu" else 0,
            field_bytes if device.type == "cpu" else 0,
        )
    else:
        assert slot_bytes == (
            scratch_fields * field_bytes,
            field_bytes,
            field_bytes,
            field_bytes,
            field_bytes,
            field_bytes if device.type == "cuda" else 0,
            field_bytes if device.type == "cuda" else 0,
            field_bytes if device.type == "cuda" else 0,
        )


def test_native_plan_rejects_an_abi_version_mismatch():
    config = make_plan_config(
        dimension=NativeDimension.TM2D,
        operation=NativeOperation.FORWARD,
        device=torch.device("cpu"),
        dtype=torch.float64,
        stencil=2,
        nt=1,
        n_shots=1,
        spatial_shape=(4, 4),
        n_sources_per_shot=0,
        n_receivers_per_shot=0,
        step_ratio=1,
        start_t=0,
        pml=(1, 1, 3, 3),
        reciprocal_spacing=(1.0, 1.0),
        dt=1.0,
    )
    config.abi_version += 1

    with pytest.raises(RuntimeError, match="ABI mismatch"):
        NativeExecutionPlan(config)


def _run_grad(
    storage_mode: str,
    *,
    storage_compression: bool,
    stream: torch.cuda.Stream | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    device = torch.device("cuda")
    dtype = torch.float32

    ny, nx = 32, 32
    eps_r = 10.0
    conductivity = 1e-3

    epsilon = torch.full(
        (ny, nx), eps_r, device=device, dtype=dtype, requires_grad=True
    )
    sigma = torch.full_like(epsilon, conductivity, requires_grad=True)
    mu = torch.ones_like(epsilon)

    freq0 = 9e8
    dt = 1e-11
    nt = 64

    wavelet = tide.ricker(
        freq0, nt, dt, peak_time=1.0 / freq0, dtype=dtype, device=device
    )
    n_shots = 2
    source_amplitude = wavelet.view(1, 1, nt).repeat(n_shots, 1, 1)

    src_y, src_x = ny // 2, nx // 2
    rec_y, rec_x = ny // 2, nx // 2 + 4
    source_location = torch.tensor(
        [[[src_y, src_x]], [[src_y, src_x]]],
        device=device,
        dtype=torch.int64,
    )
    receiver_location = torch.tensor(
        [[[rec_y, rec_x]], [[rec_y, rec_x]]],
        device=device,
        dtype=torch.int64,
    )

    context = torch.cuda.stream(stream) if stream is not None else nullcontext()
    with context:
        *_, receivers = tide.maxwell._kernel_api.maxwelltm(
            epsilon,
            sigma,
            mu,
            grid_spacing=0.005,
            dt=dt,
            source_amplitude=source_amplitude,
            source_location=source_location,
            receiver_location=receiver_location,
            stencil=2,
            pml_width=8,
            save_snapshots=None,
            model_gradient_sampling_interval=2,
            storage_mode=storage_mode,
            storage_compression=storage_compression,
        )

        loss = receivers.square().sum()
        loss.backward()
    torch.cuda.synchronize()

    assert epsilon.grad is not None
    assert sigma.grad is not None

    return (
        epsilon.grad.detach().cpu(),
        sigma.grad.detach().cpu(),
        receivers.detach().cpu(),
    )


class _FakeStream:
    def __init__(self, handle: int) -> None:
        self.cuda_stream = handle


def test_make_tm_storage_streams_skips_storage_stream_for_device_mode(monkeypatch):
    compute_stream = _FakeStream(303)

    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda device=None: compute_stream
    )
    monkeypatch.setattr(
        torch.cuda,
        "Stream",
        lambda device=None: pytest.fail("storage stream should not be created"),
    )

    compute_handle, storage_handle, keepalive = _make_tm_storage_streams(
        torch.device("cuda"), STORAGE_DEVICE
    )

    assert compute_handle == 303
    assert storage_handle == 0
    assert keepalive == (compute_stream,)


@pytest.mark.cuda
@pytest.mark.numerical
def test_bf16_storage_preserves_forward_and_bounded_gradient_error():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for this test.")

    eps_full, sig_full, rec_full = _run_grad("device", storage_compression=False)
    eps_bf16, sig_bf16, rec_bf16 = _run_grad("device", storage_compression=True)

    torch.testing.assert_close(rec_bf16, rec_full, rtol=0.0, atol=0.0)
    for compressed, full in ((eps_bf16, eps_full), (sig_bf16, sig_full)):
        assert relative_l2(compressed, full) < 1.0e-2
        assert cosine_similarity(compressed, full) > 0.999


def test_storage_mode_none_routes_gradients_per_fallback_policy():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for this test.")

    example = make_tm2d_example(
        shape=(16, 16),
        nt=16,
        grid_spacing=0.005,
        dt=1e-11,
        frequency=9e8,
        device="cuda",
        source_location=(8, 8),
        receiver_locations=((8, 9),),
        pml_width=4,
        stencil=2,
    )
    epsilon = example.epsilon.clone().requires_grad_(True)
    sigma = example.sigma.clone().requires_grad_(True)

    with pytest.raises(NotImplementedError, match="storage_mode='none'"):
        example.run(
            epsilon=epsilon,
            sigma=sigma,
            storage_mode="none",
            fallback="error",
        )

    receiver = example.run(
        epsilon=epsilon,
        sigma=sigma,
        storage_mode="none",
        fallback="reference",
    )[-1]
    gradients = torch.autograd.grad(receiver.square().sum(), (epsilon, sigma))
    for gradient in gradients:
        assert torch.isfinite(gradient).all()
        assert torch.count_nonzero(gradient) > 0


def _enqueue_tm_forward(
    stream: torch.cuda.Stream | None = None,
    *,
    shape: tuple[int, int] = (32, 32),
    grid_spacing: float | tuple[float, float] = 0.005,
    nt: int = 48,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    device = torch.device("cuda")
    dtype = torch.float32
    ny, nx = shape

    context = torch.cuda.stream(stream) if stream is not None else nullcontext()
    with context:
        epsilon = torch.full(shape, 5.0, device=device, dtype=dtype)
        sigma = torch.full_like(epsilon, 1e-3)
        mu = torch.ones_like(epsilon)

        dt = 1e-11
        freq0 = 9e8
        wavelet = tide.ricker(
            freq0, nt, dt, peak_time=1.0 / freq0, dtype=dtype, device=device
        )
        source_amplitude = wavelet.view(1, 1, nt).repeat(2, 1, 1)
        source_location = torch.tensor(
            [[[ny // 2, nx // 2]], [[ny // 2, nx // 2]]],
            device=device,
            dtype=torch.int64,
        )
        receiver_location = torch.tensor(
            [[[ny // 2, nx // 2 + 3]], [[ny // 2, nx // 2 + 3]]],
            device=device,
            dtype=torch.int64,
        )

        receivers = tide.maxwell._kernel_api.maxwelltm(
            epsilon,
            sigma,
            mu,
            grid_spacing=grid_spacing,
            dt=dt,
            source_amplitude=source_amplitude,
            source_location=source_location,
            receiver_location=receiver_location,
            stencil=2,
            pml_width=8,
            save_snapshots=None,
            storage_mode="none",
        )[-1]
    keepalive = (
        epsilon,
        sigma,
        mu,
        source_amplitude,
        source_location,
        receiver_location,
    )
    return receivers, keepalive


def _run_tm_forward(
    stream: torch.cuda.Stream | None = None,
    *,
    shape: tuple[int, int] = (32, 32),
    grid_spacing: float | tuple[float, float] = 0.005,
    nt: int = 48,
) -> torch.Tensor:
    receivers, _ = _enqueue_tm_forward(
        stream, shape=shape, grid_spacing=grid_spacing, nt=nt
    )
    torch.cuda.synchronize()
    return receivers.detach().cpu()


def test_tm_plain_forward_matches_on_custom_current_stream():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for stream-aware forward tests.")

    rec_base = _run_tm_forward()
    rec_stream = _run_tm_forward(stream=torch.cuda.Stream())

    torch.testing.assert_close(rec_stream, rec_base, rtol=1e-5, atol=1e-6)


@pytest.mark.cuda
def test_tm_launch_configs_are_isolated_across_concurrent_streams():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for concurrent stream tests.")

    workload = {"shape": (128, 128), "nt": 256}
    spacing_a = (0.004, 0.006)
    spacing_b = (0.009, 0.012)
    reference_a = _run_tm_forward(grid_spacing=spacing_a, **workload)
    reference_b = _run_tm_forward(grid_spacing=spacing_b, **workload)
    assert not torch.allclose(reference_a, reference_b, rtol=1e-4, atol=1e-7)

    stream_a = torch.cuda.Stream()
    stream_b = torch.cuda.Stream()
    blocker = torch.cuda.Stream()
    gate = torch.cuda.Event()
    with torch.cuda.stream(blocker):
        torch.cuda._sleep(100_000_000)
        gate.record()
    stream_a.wait_event(gate)
    pending = [
        _enqueue_tm_forward(stream_a, grid_spacing=spacing_a, **workload),
        _enqueue_tm_forward(stream_b, grid_spacing=spacing_b, **workload),
    ]
    stream_a.synchronize()
    stream_b.synchronize()

    torch.testing.assert_close(
        pending[0][0].detach().cpu(), reference_a, rtol=1e-5, atol=1e-6
    )
    torch.testing.assert_close(
        pending[1][0].detach().cpu(), reference_b, rtol=1e-5, atol=1e-6
    )


# --- test_maxwell3d_storage_modes.py ---


def _run_3d_grad(
    storage_mode: str,
    *,
    stream: torch.cuda.Stream | None = None,
    storage_compression: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    device = torch.device("cuda")
    dtype = torch.float32
    nz, ny, nx = 6, 7, 8
    nt = 10

    epsilon = torch.full(
        (nz, ny, nx), 4.0, device=device, dtype=dtype, requires_grad=True
    )
    sigma = torch.full_like(epsilon, 2e-4, requires_grad=True)
    mu = torch.ones_like(epsilon)

    source_location = torch.tensor([[[2, 3, 2]]], dtype=torch.long, device=device)
    receiver_location = torch.tensor([[[2, 3, 5]]], dtype=torch.long, device=device)
    source_amplitude = tide.ricker(
        80e6, nt, 4e-11, peak_time=1.0 / 80e6, dtype=dtype, device=device
    ).view(1, 1, nt)

    context = torch.cuda.stream(stream) if stream is not None else nullcontext()
    with context:
        receivers = tide.maxwell._kernel_api.maxwell3d(
            epsilon,
            sigma,
            mu,
            grid_spacing=[0.03, 0.02, 0.02],
            dt=4e-11,
            source_amplitude=source_amplitude,
            source_location=source_location,
            receiver_location=receiver_location,
            pml_width=2,
            python_backend=False,
            storage_mode=storage_mode,
            storage_compression=storage_compression,
        )[-1]
        receivers.square().sum().backward()
    torch.cuda.synchronize()

    assert epsilon.grad is not None
    assert sigma.grad is not None
    return (
        epsilon.grad.detach().cpu(),
        sigma.grad.detach().cpu(),
        receivers.detach().cpu(),
    )


def _run_3d_single_material_grad(
    parameter: str,
    *,
    storage_compression: bool,
    combined: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = torch.device("cuda")
    dtype = torch.float32
    nz, ny, nx = 8, 9, 10
    nt = 32

    epsilon = torch.full((nz, ny, nx), 4.0, device=device, dtype=dtype)
    sigma = torch.full_like(epsilon, 2e-4)
    target = epsilon if parameter == "epsilon" else sigma
    target.requires_grad_(True)
    if not combined:
        (sigma if parameter == "epsilon" else epsilon).requires_grad_(True)

    source_location = torch.tensor([[[3, 4, 3]]], dtype=torch.long, device=device)
    receiver_location = torch.tensor([[[3, 4, 6]]], dtype=torch.long, device=device)
    source_amplitude = tide.ricker(
        1e9, nt, 4e-11, peak_time=3e-10, dtype=dtype, device=device
    ).view(1, 1, nt)
    receivers = tide.maxwell._kernel_api.maxwell3d(
        epsilon,
        sigma,
        torch.ones_like(epsilon),
        grid_spacing=[0.03, 0.02, 0.02],
        dt=4e-11,
        source_amplitude=source_amplitude,
        source_location=source_location,
        receiver_location=receiver_location,
        pml_width=2,
        python_backend=False,
        storage_mode="device",
        storage_compression=storage_compression,
    )[-1]
    receivers.square().sum().backward()
    torch.cuda.synchronize()

    assert target.grad is not None
    return target.grad.detach().cpu(), receivers.detach().cpu()


@pytest.mark.cuda
@pytest.mark.numerical
@pytest.mark.parametrize("parameter", ["epsilon", "sigma"])
@pytest.mark.parametrize("storage_compression", [False, True])
def test_maxwell3d_single_material_combined_snapshot_matches_raw(
    parameter: str, storage_compression: bool
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for Maxwell3D combined snapshot tests.")

    combined_grad, combined_receiver = _run_3d_single_material_grad(
        parameter,
        storage_compression=storage_compression,
        combined=True,
    )
    raw_grad, raw_receiver = _run_3d_single_material_grad(
        parameter,
        storage_compression=storage_compression,
        combined=False,
    )

    torch.testing.assert_close(combined_receiver, raw_receiver, rtol=0.0, atol=0.0)
    tolerance = 2e-5 if not storage_compression else 1e-2
    assert relative_l2(combined_grad, raw_grad) < tolerance
    assert cosine_similarity(combined_grad, raw_grad) > 0.999


def test_em3d_storage_descriptor_uses_versioned_roles():
    tensors = [torch.empty(1) for _ in EM3DStorageRole]
    storage = make_native_storage(
        dict(zip(EM3DStorageRole, tensors, strict=True)),
        storage_format=0,
        shot_bytes=64,
    )

    assert storage.abi_version == NATIVE_ABI_VERSION
    assert storage.role_count == len(EM3DStorageRole)
    assert tuple(storage.roles[int(role)] for role in EM3DStorageRole) == tuple(
        tensor.data_ptr() for tensor in tensors
    )
    assert storage.shot_bytes == 64


def _enqueue_3d_forward(
    stream: torch.cuda.Stream | None = None,
    *,
    shape: tuple[int, int, int] = (6, 7, 8),
    grid_spacing: tuple[float, float, float] = (0.03, 0.02, 0.02),
    nt: int = 10,
    callback_frequency: int = 1,
    callback_steps: list[int] | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    device = torch.device("cuda")
    dtype = torch.float32
    nz, ny, nx = shape

    kwargs = {}
    if callback_steps is not None:

        def _forward_callback(state):
            callback_steps.append(state.step)
            assert state.get_wavefield("Ey", view="inner").shape == (1, nz, ny, nx)

        kwargs["forward_callback"] = _forward_callback
        kwargs["callback_frequency"] = callback_frequency

    context = torch.cuda.stream(stream) if stream is not None else nullcontext()
    with context:
        epsilon = torch.full(shape, 4.0, device=device, dtype=dtype)
        sigma = torch.full_like(epsilon, 2e-4)
        mu = torch.ones_like(epsilon)
        source_location = torch.tensor(
            [[[nz // 2, ny // 2, nx // 2]]], dtype=torch.long, device=device
        )
        receiver_location = torch.tensor(
            [[[nz // 2, ny // 2, nx // 2 + 3]]],
            dtype=torch.long,
            device=device,
        )
        source_amplitude = tide.ricker(
            80e6, nt, 4e-11, peak_time=1.0 / 80e6, dtype=dtype, device=device
        ).view(1, 1, nt)

        receivers = tide.maxwell._kernel_api.maxwell3d(
            epsilon,
            sigma,
            mu,
            grid_spacing=grid_spacing,
            dt=4e-11,
            source_amplitude=source_amplitude,
            source_location=source_location,
            receiver_location=receiver_location,
            pml_width=2,
            python_backend=False,
            storage_mode="none",
            **kwargs,
        )[-1]
    keepalive = (
        epsilon,
        sigma,
        mu,
        source_amplitude,
        source_location,
        receiver_location,
    )
    return receivers, keepalive


def _run_3d_forward(
    stream: torch.cuda.Stream | None = None,
    *,
    shape: tuple[int, int, int] = (6, 7, 8),
    grid_spacing: tuple[float, float, float] = (0.03, 0.02, 0.02),
    nt: int = 10,
    callback_frequency: int = 1,
    callback_steps: list[int] | None = None,
) -> torch.Tensor:
    receivers, _ = _enqueue_3d_forward(
        stream,
        shape=shape,
        grid_spacing=grid_spacing,
        nt=nt,
        callback_frequency=callback_frequency,
        callback_steps=callback_steps,
    )
    torch.cuda.synchronize()
    return receivers.detach().cpu()


def test_maxwell3d_plain_forward_matches_on_custom_current_stream():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for stream-aware Maxwell3D tests.")

    rec_base = _run_3d_forward()
    rec_stream = _run_3d_forward(stream=torch.cuda.Stream())

    torch.testing.assert_close(rec_stream, rec_base, rtol=1e-5, atol=1e-6)


@pytest.mark.cuda
def test_em3d_launch_configs_are_isolated_across_concurrent_streams():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for concurrent stream tests.")

    workload = {"shape": (32, 32, 32), "nt": 128}
    spacing_a = (0.020, 0.024, 0.028)
    spacing_b = (0.035, 0.040, 0.045)
    reference_a = _run_3d_forward(grid_spacing=spacing_a, **workload)
    reference_b = _run_3d_forward(grid_spacing=spacing_b, **workload)
    assert not torch.allclose(reference_a, reference_b, rtol=1e-4, atol=1e-7)

    stream_a = torch.cuda.Stream()
    stream_b = torch.cuda.Stream()
    blocker = torch.cuda.Stream()
    gate = torch.cuda.Event()
    with torch.cuda.stream(blocker):
        torch.cuda._sleep(100_000_000)
        gate.record()
    stream_a.wait_event(gate)
    pending = [
        _enqueue_3d_forward(stream_a, grid_spacing=spacing_a, **workload),
        _enqueue_3d_forward(stream_b, grid_spacing=spacing_b, **workload),
    ]
    stream_a.synchronize()
    stream_b.synchronize()

    torch.testing.assert_close(
        pending[0][0].detach().cpu(), reference_a, rtol=1e-5, atol=1e-6
    )
    torch.testing.assert_close(
        pending[1][0].detach().cpu(), reference_b, rtol=1e-5, atol=1e-6
    )


@pytest.mark.cuda
@pytest.mark.numerical
def test_maxwell3d_bf16_storage_preserves_forward_and_gradient_direction():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for Maxwell3D BF16 storage tests.")

    eps_full, sig_full, rec_full = _run_3d_grad("device", storage_compression=False)
    eps_bf16, sig_bf16, rec_bf16 = _run_3d_grad("device", storage_compression=True)

    torch.testing.assert_close(rec_bf16, rec_full, rtol=0.0, atol=0.0)
    for compressed, full in ((eps_bf16, eps_full), (sig_bf16, sig_full)):
        assert relative_l2(compressed, full) < 1.0e-2
        assert cosine_similarity(compressed, full) > 0.999
