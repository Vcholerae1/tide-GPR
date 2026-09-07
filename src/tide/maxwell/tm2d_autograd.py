from typing import Any

import torch

from ..callbacks import Callback, CallbackState
from ..native_execution import (
    NativeDimension,
    NativeExecutionPlan,
    NativeOperation,
    NativePlanFlag,
    TM2DBuffer,
    TM2DStorageRole,
    TM2DWorkspaceRole,
    make_native_buffer_set,
    make_native_storage,
    make_native_workspace,
    make_plan_config,
    native_prepare_material,
    native_prepare_source,
    native_source_vjp,
)
from ..storage import STORAGE_NONE, SnapshotAllocator, resolve_snapshot_storage
from .common import (
    _get_ctx_handle,
    _make_compute_stream,
    _register_ctx_handle,
    _release_ctx_handle,
)
from .tm2d_helpers import (
    _make_tm_storage_streams,
    _physical_tm2d_adjoint_callback_wavefields,
    _physical_tm2d_callback_wavefields,
)


class MaxwellTMForwardFunc(torch.autograd.Function):
    """Autograd function for the 2D TM Maxwell native backend."""

    @staticmethod
    def forward(
        epsilon: torch.Tensor,
        sigma: torch.Tensor,
        mu: torch.Tensor,
        source_amplitude: torch.Tensor,
        ay: torch.Tensor,
        by: torch.Tensor,
        ay_h: torch.Tensor,
        by_h: torch.Tensor,
        ax: torch.Tensor,
        bx: torch.Tensor,
        ax_h: torch.Tensor,
        bx_h: torch.Tensor,
        ky: torch.Tensor,
        ky_h: torch.Tensor,
        kx: torch.Tensor,
        kx_h: torch.Tensor,
        sources_i: torch.Tensor,
        receivers_i: torch.Tensor,
        rdy: float,
        rdx: float,
        dt: float,
        nt: int,
        n_shots: int,
        ny: int,
        nx: int,
        n_sources: int,
        n_receivers: int,
        step_ratio: int,
        accuracy: int,
        ca_batched: bool,
        cb_batched: bool,
        cq_batched: bool,
        pml_y0: int,
        pml_x0: int,
        pml_y1: int,
        pml_x1: int,
        fd_pad: tuple[int, int, int, int],
        pml_width: tuple[int, int, int, int],
        models: dict,
        forward_callback: Callback | None,
        backward_callback: Callback | None,
        callback_frequency: int,
        scale_ctx: dict[str, Any] | None,
        storage_mode_str: str,
        storage_format: int,
        storage_compression: bool | str,
        Ey: torch.Tensor,
        Hx: torch.Tensor,
        Hz: torch.Tensor,
        m_Ey_x: torch.Tensor,
        m_Ey_z: torch.Tensor,
        m_Hx_z: torch.Tensor,
        m_Hz_x: torch.Tensor,
        n_threads: int,
        backend_device: torch.device,
    ) -> tuple[Any, ...]:

        device = Ey.device
        coeff_dtype = epsilon.dtype
        receiver_dtype = coeff_dtype
        epsilon_requires_grad = epsilon.requires_grad
        sigma_requires_grad = sigma.requires_grad
        source_requires_grad = source_amplitude.requires_grad
        model_requires_grad = epsilon_requires_grad or sigma_requires_grad
        ca_requires_grad = epsilon_requires_grad
        cb_requires_grad = sigma_requires_grad
        needs_grad = model_requires_grad or source_requires_grad
        ca = torch.empty_like(epsilon)
        cb = torch.empty_like(epsilon)
        cq = torch.empty_like(epsilon)

        if n_receivers > 0:
            receiver_amplitudes = torch.zeros(
                nt, n_shots, n_receivers, device=device, dtype=receiver_dtype
            )
        else:
            receiver_amplitudes = torch.empty(0, device=device, dtype=receiver_dtype)

        prepare_stream_handle, prepare_stream_keepalive = _make_compute_stream(
            backend_device
        )
        native_prepare_material(
            dimension=NativeDimension.TM2D,
            stencil=accuracy,
            epsilon=epsilon,
            sigma=sigma,
            mu=mu,
            ca=ca,
            cb=cb,
            cq=cq,
            dt=dt,
            stream=prepare_stream_handle,
        )
        if n_sources > 0 and source_amplitude.numel() > 0:
            source_amplitudes_scaled = torch.empty_like(source_amplitude)
            native_prepare_source(
                dimension=NativeDimension.TM2D,
                stencil=accuracy,
                source=source_amplitude,
                cb=cb,
                source_index=sources_i,
                source_term=source_amplitudes_scaled,
                source_scale=-rdy * rdx,
                nt=nt,
                n_shots=n_shots,
                n_sources_per_shot=n_sources,
                model_numel=ny * nx,
                cb_batched=cb_batched,
                stream=prepare_stream_handle,
            )
        else:
            source_amplitudes_scaled = torch.empty(0, device=device, dtype=coeff_dtype)

        backward_storage_tensors: list[torch.Tensor] = []
        storage_mode = STORAGE_NONE
        shot_bytes_uncomp = 0
        storage_spec = resolve_snapshot_storage(
            storage_mode=storage_mode_str,
            storage_compression=storage_compression if needs_grad else False,
            dtype=coeff_dtype,
            device=device,
            nt=nt,
            step_ratio=step_ratio,
            shot_shape=(n_shots, ny, nx),
            enabled=needs_grad,
        )
        snapshot_allocator = SnapshotAllocator(storage_spec, device)
        native_storage = None
        if needs_grad:
            storage_mode = storage_spec.mode
            compute_stream_handle, _storage_stream_handle, stream_keepalive = (
                _make_tm_storage_streams(device, storage_mode)
            )
            if storage_spec.format != storage_format:
                raise RuntimeError("Mismatched TM2D storage format resolution.")
            shot_bytes_uncomp = storage_spec.shot_bytes
            ey_store = snapshot_allocator.direct(ca_requires_grad)
            curl_store = snapshot_allocator.direct(cb_requires_grad)
            backward_storage_tensors = [ey_store, curl_store]
            native_storage = make_native_storage(
                {
                    TM2DStorageRole.EY: ey_store,
                    TM2DStorageRole.CURL_H: curl_store,
                },
                storage_format=storage_format,
                shot_bytes=shot_bytes_uncomp,
            )
        else:
            compute_stream_handle, stream_keepalive = _make_compute_stream(
                backend_device
            )

        flags = NativePlanFlag(0)
        if ca_batched:
            flags |= NativePlanFlag.CA_BATCHED
        if cb_batched:
            flags |= NativePlanFlag.CB_BATCHED
        if cq_batched:
            flags |= NativePlanFlag.CQ_BATCHED
        if ca_requires_grad:
            flags |= NativePlanFlag.CA_REQUIRES_GRAD
        if cb_requires_grad:
            flags |= NativePlanFlag.CB_REQUIRES_GRAD
        if needs_grad:
            flags |= NativePlanFlag.PHYSICAL_SNAPSHOTS

        native_buffers = make_native_buffer_set(
            {
                TM2DBuffer.CA: ca,
                TM2DBuffer.CB: cb,
                TM2DBuffer.CQ: cq,
                TM2DBuffer.SOURCE: source_amplitudes_scaled,
                TM2DBuffer.EY: Ey,
                TM2DBuffer.HX: Hx,
                TM2DBuffer.HZ: Hz,
                TM2DBuffer.MEMORY_EY_X: m_Ey_x,
                TM2DBuffer.MEMORY_EY_Z: m_Ey_z,
                TM2DBuffer.MEMORY_HX_Z: m_Hx_z,
                TM2DBuffer.MEMORY_HZ_X: m_Hz_x,
                TM2DBuffer.RECEIVER: receiver_amplitudes,
                TM2DBuffer.CPML_AY: ay,
                TM2DBuffer.CPML_BY: by,
                TM2DBuffer.CPML_AYH: ay_h,
                TM2DBuffer.CPML_BYH: by_h,
                TM2DBuffer.CPML_AX: ax,
                TM2DBuffer.CPML_BX: bx,
                TM2DBuffer.CPML_AXH: ax_h,
                TM2DBuffer.CPML_BXH: bx_h,
                TM2DBuffer.CPML_KY: ky,
                TM2DBuffer.CPML_KYH: ky_h,
                TM2DBuffer.CPML_KX: kx,
                TM2DBuffer.CPML_KXH: kx_h,
                TM2DBuffer.SOURCE_INDEX: sources_i,
                TM2DBuffer.RECEIVER_INDEX: receivers_i,
            }
        )
        native_workspace = make_native_workspace({}, stream=compute_stream_handle)
        effective_callback_freq = (
            nt // step_ratio if forward_callback is None else callback_frequency
        )

        for step in range(0, nt // step_ratio, effective_callback_freq):
            step_nt = min(effective_callback_freq, nt // step_ratio - step) * step_ratio
            start_t = step * step_ratio
            config = make_plan_config(
                dimension=NativeDimension.TM2D,
                operation=NativeOperation.VJP
                if needs_grad
                else NativeOperation.FORWARD,
                device=backend_device,
                dtype=coeff_dtype,
                stencil=accuracy,
                nt=step_nt,
                n_shots=n_shots,
                spatial_shape=(ny, nx),
                n_sources_per_shot=n_sources,
                n_receivers_per_shot=n_receivers,
                step_ratio=step_ratio,
                start_t=start_t,
                pml=(pml_y0, pml_x0, pml_y1, pml_x1),
                reciprocal_spacing=(rdy, rdx),
                dt=dt,
                flags=flags,
                n_threads=n_threads,
            )
            with NativeExecutionPlan(config) as plan:
                plan.execute_forward(
                    native_buffers,
                    storage=native_storage,
                    workspace=native_workspace,
                )

            if forward_callback is not None:
                callback_wavefields = _physical_tm2d_callback_wavefields(
                    {
                        "Ey": Ey,
                        "Hx": Hx,
                        "Hz": Hz,
                        "m_Ey_x": m_Ey_x,
                        "m_Ey_z": m_Ey_z,
                        "m_Hx_z": m_Hx_z,
                        "m_Hz_x": m_Hz_x,
                    },
                    scale_ctx=scale_ctx,
                )
                forward_callback(
                    CallbackState(
                        dt=dt,
                        step=step + step_nt // step_ratio,
                        nt=nt // step_ratio,
                        wavefields=callback_wavefields,
                        models=models,
                        gradients={},
                        fd_pad=list(fd_pad),
                        pml_width=list(pml_width),
                        is_backward=False,
                    )
                )

        ctx_data = {
            "backward_storage_tensors": backward_storage_tensors,
            "storage_format": storage_format,
            "shot_bytes_uncomp": shot_bytes_uncomp,
            "epsilon": epsilon,
            "sigma": sigma,
            "mu": mu,
            "source_amplitude": source_amplitude,
            "ca": ca,
            "cb": cb,
            "cq": cq,
            "epsilon_requires_grad": epsilon_requires_grad,
            "sigma_requires_grad": sigma_requires_grad,
            "source_requires_grad": source_requires_grad,
            "scale_ctx": scale_ctx,
            "stream_keepalive": (*stream_keepalive, *prepare_stream_keepalive),
            "snapshot_allocator": snapshot_allocator,
        }
        ctx_handle = _register_ctx_handle(ctx_data)
        return (
            Ey,
            Hx,
            Hz,
            m_Ey_x,
            m_Ey_z,
            m_Hx_z,
            m_Hz_x,
            receiver_amplitudes,
            ctx_handle,
        )

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        (
            epsilon,
            sigma,
            mu,
            _source_amplitude,
            ay,
            by,
            ay_h,
            by_h,
            ax,
            bx,
            ax_h,
            bx_h,
            ky,
            ky_h,
            kx,
            kx_h,
            sources_i,
            receivers_i,
            rdy,
            rdx,
            dt,
            nt,
            n_shots,
            ny,
            nx,
            n_sources,
            n_receivers,
            step_ratio,
            accuracy,
            ca_batched,
            cb_batched,
            cq_batched,
            pml_y0,
            pml_x0,
            pml_y1,
            pml_x1,
            fd_pad,
            pml_width,
            models,
            _forward_callback,
            backward_callback,
            callback_frequency,
            _scale_ctx,
            _storage_mode_str,
            _storage_format,
            _storage_compression,
            _Ey,
            _Hx,
            _Hz,
            _m_Ey_x,
            _m_Ey_z,
            _m_Hx_z,
            _m_Hz_x,
            n_threads,
            _backend_device,
        ) = inputs

        outputs = output if isinstance(output, tuple) else (output,)
        if len(outputs) != 9:
            raise RuntimeError(
                "MaxwellTMForwardFunc expected a context handle output for setup_context."
            )
        ctx_handle = outputs[-1]
        if not isinstance(ctx_handle, torch.Tensor):
            raise RuntimeError("MaxwellTMForwardFunc context handle must be a Tensor.")

        ctx_handle_id = int(ctx_handle.item())
        ctx_data = _get_ctx_handle(ctx_handle_id)
        ctx._ctx_handle_id = ctx_handle_id
        epsilon = ctx_data["epsilon"]
        sigma = ctx_data["sigma"]
        mu = ctx_data["mu"]
        source_amplitude = ctx_data["source_amplitude"]
        ca = ctx_data["ca"]
        cb = ctx_data["cb"]
        cq = ctx_data["cq"]
        backward_storage_tensors = ctx_data["backward_storage_tensors"]

        ctx.save_for_backward(
            epsilon,
            sigma,
            mu,
            source_amplitude,
            ca,
            cb,
            cq,
            ay,
            by,
            ay_h,
            by_h,
            ax,
            bx,
            ax_h,
            bx_h,
            ky,
            ky_h,
            kx,
            kx_h,
            sources_i,
            receivers_i,
            *backward_storage_tensors,
        )
        ctx.stream_keepalive = ctx_data["stream_keepalive"]
        ctx.snapshot_allocator = ctx_data["snapshot_allocator"]
        ctx.rdy = rdy
        ctx.rdx = rdx
        ctx.dt = dt
        ctx.nt = nt
        ctx.n_shots = n_shots
        ctx.ny = ny
        ctx.nx = nx
        ctx.n_sources = n_sources
        ctx.n_receivers = n_receivers
        ctx.step_ratio = step_ratio
        ctx.accuracy = accuracy
        ctx.ca_batched = ca_batched
        ctx.cb_batched = cb_batched
        ctx.cq_batched = cq_batched
        ctx.pml_y0 = pml_y0
        ctx.pml_x0 = pml_x0
        ctx.pml_y1 = pml_y1
        ctx.pml_x1 = pml_x1
        ctx.epsilon_requires_grad = ctx_data["epsilon_requires_grad"]
        ctx.sigma_requires_grad = ctx_data["sigma_requires_grad"]
        ctx.source_requires_grad = ctx_data["source_requires_grad"]
        ctx.storage_format = ctx_data["storage_format"]
        ctx.shot_bytes_uncomp = ctx_data["shot_bytes_uncomp"]
        ctx.fd_pad = fd_pad
        ctx.pml_width = pml_width
        ctx.models = models
        ctx.backward_callback = backward_callback
        ctx.callback_frequency = callback_frequency
        ctx.source_amplitude = source_amplitude
        ctx.n_threads = n_threads
        ctx.backend_device = _backend_device
        ctx.scale_ctx = ctx_data["scale_ctx"]

    @staticmethod
    def backward(
        ctx: Any, *grad_outputs: torch.Tensor
    ) -> tuple[torch.Tensor | None, ...]:

        grad_outputs_list = list(grad_outputs)
        if len(grad_outputs_list) == 9:
            grad_outputs_list.pop()

        (
            grad_Ey,
            grad_Hx,
            grad_Hz,
            grad_m_Ey_x,
            grad_m_Ey_z,
            grad_m_Hx_z,
            grad_m_Hz_x,
            grad_r,
        ) = grad_outputs_list
        del (
            grad_Ey,
            grad_Hx,
            grad_Hz,
            grad_m_Ey_x,
            grad_m_Ey_z,
            grad_m_Hx_z,
            grad_m_Hz_x,
        )

        saved = ctx.saved_tensors
        epsilon, sigma, mu, source_amplitude = saved[0:4]
        ca, cb, cq = saved[4], saved[5], saved[6]
        ay, by, ay_h, by_h = saved[7], saved[8], saved[9], saved[10]
        ax, bx, ax_h, bx_h = saved[11], saved[12], saved[13], saved[14]
        ky, ky_h, kx, kx_h = saved[15], saved[16], saved[17], saved[18]
        sources_i, receivers_i = saved[19], saved[20]
        ey_store, curl_store = saved[21], saved[22]

        device = ca.device
        coeff_dtype = ca.dtype
        scale_ctx = ctx.scale_ctx

        rdy = ctx.rdy
        rdx = ctx.rdx
        dt = ctx.dt
        nt = ctx.nt
        n_shots = ctx.n_shots
        ny = ctx.ny
        nx = ctx.nx
        n_sources = ctx.n_sources
        n_receivers = ctx.n_receivers
        step_ratio = ctx.step_ratio
        accuracy = ctx.accuracy
        ca_batched = ctx.ca_batched
        cb_batched = ctx.cb_batched
        cq_batched = ctx.cq_batched
        pml_y0 = ctx.pml_y0
        pml_x0 = ctx.pml_x0
        pml_y1 = ctx.pml_y1
        pml_x1 = ctx.pml_x1
        epsilon_requires_grad = ctx.epsilon_requires_grad
        sigma_requires_grad = ctx.sigma_requires_grad
        source_requires_grad = ctx.source_requires_grad
        ca_requires_grad = epsilon_requires_grad
        cb_requires_grad = sigma_requires_grad
        pml_width = ctx.pml_width
        storage_format = ctx.storage_format
        shot_bytes_uncomp = ctx.shot_bytes_uncomp

        if grad_r is None or grad_r.numel() == 0:
            grad_r = torch.zeros(
                nt,
                n_shots,
                n_receivers,
                device=device,
                dtype=coeff_dtype,
            )
        else:
            grad_r = grad_r.contiguous()

        lambda_ey = torch.zeros(n_shots, ny, nx, device=device, dtype=coeff_dtype)
        lambda_hx = torch.zeros(n_shots, ny, nx, device=device, dtype=coeff_dtype)
        lambda_hz = torch.zeros(n_shots, ny, nx, device=device, dtype=coeff_dtype)
        m_lambda_ey_x = torch.zeros(n_shots, ny, nx, device=device, dtype=coeff_dtype)
        m_lambda_ey_z = torch.zeros(n_shots, ny, nx, device=device, dtype=coeff_dtype)
        m_lambda_hx_z = torch.zeros(n_shots, ny, nx, device=device, dtype=coeff_dtype)
        m_lambda_hz_x = torch.zeros(n_shots, ny, nx, device=device, dtype=coeff_dtype)
        adjoint_memory_scratch = torch.empty(
            4, n_shots, ny, nx, device=device, dtype=coeff_dtype
        )

        if n_sources > 0:
            grad_f = torch.zeros(
                nt, n_shots, n_sources, device=device, dtype=coeff_dtype
            )
        else:
            grad_f = torch.empty(0, device=device, dtype=coeff_dtype)

        if epsilon_requires_grad:
            grad_epsilon_model = (
                torch.zeros(n_shots, ny, nx, device=device, dtype=coeff_dtype)
                if ca_batched
                else torch.zeros(ny, nx, device=device, dtype=coeff_dtype)
            )
            grad_epsilon_shot = torch.zeros(
                n_shots, ny, nx, device=device, dtype=coeff_dtype
            )
        else:
            grad_epsilon_model = torch.empty(0, device=device, dtype=coeff_dtype)
            grad_epsilon_shot = torch.empty(0, device=device, dtype=coeff_dtype)

        if sigma_requires_grad:
            grad_sigma_model = (
                torch.zeros(n_shots, ny, nx, device=device, dtype=coeff_dtype)
                if cb_batched
                else torch.zeros(ny, nx, device=device, dtype=coeff_dtype)
            )
            grad_sigma_shot = torch.zeros(
                n_shots, ny, nx, device=device, dtype=coeff_dtype
            )
        else:
            grad_sigma_model = torch.empty(0, device=device, dtype=coeff_dtype)
            grad_sigma_shot = torch.empty(0, device=device, dtype=coeff_dtype)

        compute_stream_handle, stream_keepalive = _make_compute_stream(
            ctx.backend_device
        )
        ctx.stream_keepalive = stream_keepalive

        backward_callback = ctx.backward_callback
        callback_frequency = ctx.callback_frequency
        fd_pad_ctx = ctx.fd_pad
        models = ctx.models
        n_threads = ctx.n_threads

        effective_callback_freq = (
            nt // step_ratio if backward_callback is None else callback_frequency
        )

        grad_epsilon = grad_epsilon_model
        grad_sigma = grad_sigma_model
        grad_source = (
            torch.empty_like(source_amplitude) if source_requires_grad else None
        )
        has_source_vjp = n_sources > 0 and source_amplitude.numel() > 0
        source_grad_epsilon = (
            torch.zeros_like(grad_epsilon_model)
            if has_source_vjp and epsilon_requires_grad
            else None
        )
        source_grad_sigma = (
            torch.zeros_like(grad_sigma_model)
            if has_source_vjp and sigma_requires_grad
            else None
        )
        flags = NativePlanFlag.PHYSICAL_SNAPSHOTS
        if ca_batched:
            flags |= NativePlanFlag.CA_BATCHED
        if cb_batched:
            flags |= NativePlanFlag.CB_BATCHED
        if cq_batched:
            flags |= NativePlanFlag.CQ_BATCHED
        if ca_requires_grad:
            flags |= NativePlanFlag.CA_REQUIRES_GRAD
        if cb_requires_grad:
            flags |= NativePlanFlag.CB_REQUIRES_GRAD

        native_buffers = make_native_buffer_set(
            {
                TM2DBuffer.CA: ca,
                TM2DBuffer.CB: cb,
                TM2DBuffer.CQ: cq,
                TM2DBuffer.GRAD_RECEIVER: grad_r,
                TM2DBuffer.CPML_AY: ay,
                TM2DBuffer.CPML_BY: by,
                TM2DBuffer.CPML_AYH: ay_h,
                TM2DBuffer.CPML_BYH: by_h,
                TM2DBuffer.CPML_AX: ax,
                TM2DBuffer.CPML_BX: bx,
                TM2DBuffer.CPML_AXH: ax_h,
                TM2DBuffer.CPML_BXH: bx_h,
                TM2DBuffer.CPML_KY: ky,
                TM2DBuffer.CPML_KYH: ky_h,
                TM2DBuffer.CPML_KX: kx,
                TM2DBuffer.CPML_KXH: kx_h,
                TM2DBuffer.SOURCE_INDEX: sources_i,
                TM2DBuffer.RECEIVER_INDEX: receivers_i,
                TM2DBuffer.LAMBDA_EY: lambda_ey,
                TM2DBuffer.LAMBDA_HX: lambda_hx,
                TM2DBuffer.LAMBDA_HZ: lambda_hz,
                TM2DBuffer.MEMORY_LAMBDA_EY_X: m_lambda_ey_x,
                TM2DBuffer.MEMORY_LAMBDA_EY_Z: m_lambda_ey_z,
                TM2DBuffer.MEMORY_LAMBDA_HX_Z: m_lambda_hx_z,
                TM2DBuffer.MEMORY_LAMBDA_HZ_X: m_lambda_hz_x,
                TM2DBuffer.GRAD_SOURCE: grad_f,
                TM2DBuffer.GRAD_CA: grad_epsilon_model,
                TM2DBuffer.GRAD_CB: grad_sigma_model,
            }
        )
        native_storage = make_native_storage(
            {
                TM2DStorageRole.EY: ey_store,
                TM2DStorageRole.CURL_H: curl_store,
            },
            storage_format=storage_format,
            shot_bytes=shot_bytes_uncomp,
        )
        native_workspace = make_native_workspace(
            {
                TM2DWorkspaceRole.ADJOINT_MEMORY: adjoint_memory_scratch,
                TM2DWorkspaceRole.GRAD_CA_PER_SHOT: grad_epsilon_shot,
                TM2DWorkspaceRole.GRAD_CB_PER_SHOT: grad_sigma_shot,
            },
            stream=compute_stream_handle,
        )
        for step in range(nt // step_ratio, 0, -effective_callback_freq):
            step_nt = min(step, effective_callback_freq) * step_ratio
            start_t = step * step_ratio
            config = make_plan_config(
                dimension=NativeDimension.TM2D,
                operation=NativeOperation.VJP,
                device=ctx.backend_device,
                dtype=coeff_dtype,
                stencil=accuracy,
                nt=step_nt,
                n_shots=n_shots,
                spatial_shape=(ny, nx),
                n_sources_per_shot=n_sources,
                n_receivers_per_shot=n_receivers,
                step_ratio=step_ratio,
                start_t=start_t,
                pml=(pml_y0, pml_x0, pml_y1, pml_x1),
                reciprocal_spacing=(rdy, rdx),
                dt=dt,
                flags=flags,
                n_threads=n_threads,
            )
            with NativeExecutionPlan(config) as plan:
                plan.execute_vjp(
                    native_buffers,
                    storage=native_storage,
                    workspace=native_workspace,
                )
            if has_source_vjp:
                first_t = start_t - step_nt
                sample_offset = first_t * n_shots * n_sources
                sample_count = step_nt * n_shots * n_sources
                source_chunk = source_amplitude.narrow(0, sample_offset, sample_count)
                grad_f_chunk = grad_f.narrow(0, first_t, step_nt)
                grad_source_chunk = (
                    grad_source.narrow(0, sample_offset, sample_count)
                    if grad_source is not None
                    else None
                )
                native_source_vjp(
                    dimension=NativeDimension.TM2D,
                    stencil=accuracy,
                    source=source_chunk,
                    cb=cb,
                    source_index=sources_i,
                    grad_source_term=grad_f_chunk,
                    grad_source=grad_source_chunk,
                    grad_epsilon=source_grad_epsilon,
                    grad_sigma=source_grad_sigma,
                    source_scale=-rdy * rdx,
                    dt=dt,
                    nt=step_nt,
                    n_shots=n_shots,
                    n_sources_per_shot=n_sources,
                    model_numel=ny * nx,
                    cb_batched=cb_batched,
                    epsilon_requires_grad=epsilon_requires_grad,
                    sigma_requires_grad=sigma_requires_grad,
                    stream=compute_stream_handle,
                )
            grad_epsilon = (
                grad_epsilon_model + source_grad_epsilon
                if source_grad_epsilon is not None
                else grad_epsilon_model
            )
            grad_sigma = (
                grad_sigma_model + source_grad_sigma
                if source_grad_sigma is not None
                else grad_sigma_model
            )

            if backward_callback is not None:
                callback_wavefields = _physical_tm2d_adjoint_callback_wavefields(
                    {
                        "lambda_Ey": lambda_ey,
                        "lambda_Hx": lambda_hx,
                        "lambda_Hz": lambda_hz,
                        "m_lambda_Ey_x": m_lambda_ey_x,
                        "m_lambda_Ey_z": m_lambda_ey_z,
                        "m_lambda_Hx_z": m_lambda_hx_z,
                        "m_lambda_Hz_x": m_lambda_hz_x,
                    },
                    scale_ctx=scale_ctx,
                )
                callback_gradients = {}
                if epsilon_requires_grad:
                    callback_gradients["epsilon"] = grad_epsilon
                if sigma_requires_grad:
                    callback_gradients["sigma"] = grad_sigma
                backward_callback(
                    CallbackState(
                        dt=dt,
                        step=step - 1,
                        nt=nt // step_ratio,
                        wavefields=callback_wavefields,
                        models=models,
                        gradients=callback_gradients,
                        fd_pad=list(fd_pad_ctx),
                        pml_width=list(pml_width),
                        is_backward=True,
                    )
                )

        grad_epsilon_out = (
            (grad_epsilon if ca_batched else grad_epsilon.unsqueeze(0))
            if epsilon_requires_grad
            else None
        )
        grad_sigma_out = (
            (grad_sigma if ca_batched else grad_sigma.unsqueeze(0))
            if sigma_requires_grad
            else None
        )
        _release_ctx_handle(getattr(ctx, "_ctx_handle_id", None))
        return (
            grad_epsilon_out,
            grad_sigma_out,
            None,
            grad_source,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


__all__ = ["MaxwellTMForwardFunc"]
