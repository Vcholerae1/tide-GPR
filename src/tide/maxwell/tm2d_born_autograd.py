from collections.abc import Sequence
from typing import Any

import torch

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
)
from ..storage import (
    STORAGE_DEVICE,
    STORAGE_NONE,
    SnapshotAllocator,
    resolve_snapshot_storage,
)
from ..validation import validate_model_gradient_sampling_interval
from .common import _get_ctx_handle, _register_ctx_handle, _release_ctx_handle
from .common import _clone_param, _directional_receiver_hvp, ReceiverMisfit
from .tm2d_helpers import _make_tm_storage_streams


def _alloc_tm2d_field(
    *,
    ctx: Any,
    device: torch.device,
    dtype: torch.dtype,
    zeros: bool = True,
) -> torch.Tensor:
    factory = torch.zeros if zeros else torch.empty
    return factory(ctx.n_shots, ctx.ny, ctx.nx, device=device, dtype=dtype)


def _zero_tensors_(
    *tensors: torch.Tensor,
) -> None:
    for tensor in tensors:
        if tensor.numel() > 0:
            tensor.zero_()


class BornTMForwardFunc(torch.autograd.Function):
    """Autograd function for the native 2D TM Born operator."""

    @staticmethod
    def forward(
        dca: torch.Tensor,
        dcb: torch.Tensor,
        ca: torch.Tensor,
        cb: torch.Tensor,
        cq: torch.Tensor,
        f0: torch.Tensor,
        df: torch.Tensor,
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
        dEy: torch.Tensor,
        dHx: torch.Tensor,
        dHz: torch.Tensor,
        dm_Ey_x: torch.Tensor,
        dm_Ey_z: torch.Tensor,
        dm_Hx_z: torch.Tensor,
        dm_Hz_x: torch.Tensor,
        n_threads: int,
        backend_device: torch.device,
        cached_ey_store: torch.Tensor | None = None,
        cached_curl_store: torch.Tensor | None = None,
        cached_background_receiver: torch.Tensor | None = None,
        reuse_background: bool = False,
        cached_lambda_store: torch.Tensor | None = None,
        capture_background_adjoint: bool = False,
        background_n_shots: int = 0,
        enable_second_order: bool = True,
    ) -> tuple[Any, ...]:

        device = dEy.device
        coeff_dtype = ca.dtype
        if cached_ey_store is None:
            cached_ey_store = torch.empty(0, device=device, dtype=coeff_dtype)
        if cached_curl_store is None:
            cached_curl_store = torch.empty(0, device=device, dtype=coeff_dtype)
        if cached_background_receiver is None:
            cached_background_receiver = torch.empty(
                0, device=device, dtype=coeff_dtype
            )
        if cached_lambda_store is None:
            cached_lambda_store = torch.empty(0, device=device, dtype=coeff_dtype)
        if background_n_shots <= 0:
            background_n_shots = n_shots

        dca_requires_grad = dca.requires_grad
        dcb_requires_grad = dcb.requires_grad
        df_requires_grad = df.requires_grad
        background_grad_possible = (
            ca.requires_grad or cb.requires_grad or f0.requires_grad
        )
        if reuse_background:
            if device.type != "cuda":
                raise NotImplementedError(
                    "Reusable TM2D background snapshots currently require CUDA."
                )
            if storage_mode_str != "device" or step_ratio != 1:
                raise NotImplementedError(
                    "Reusable TM2D background snapshots require "
                    "storage_mode='device' and model gradient sampling interval 1."
                )
        store_ey_needed = dca_requires_grad or background_grad_possible
        store_curl_needed = dcb_requires_grad or background_grad_possible
        needs_storage = store_ey_needed or store_curl_needed

        if n_receivers > 0:
            receiver_amplitudes = torch.zeros(
                nt, n_shots, n_receivers, device=device, dtype=coeff_dtype
            )
            background_receiver_amplitudes = torch.zeros_like(receiver_amplitudes)
        else:
            receiver_amplitudes = torch.empty(0, device=device, dtype=coeff_dtype)
            background_receiver_amplitudes = torch.empty(
                0, device=device, dtype=coeff_dtype
            )

        backward_storage_tensors: list[torch.Tensor]
        storage_mode = STORAGE_NONE
        shot_bytes_uncomp = 0
        storage_spec = resolve_snapshot_storage(
            storage_mode=storage_mode_str,
            storage_compression=storage_compression if needs_storage else False,
            dtype=coeff_dtype,
            device=device,
            nt=nt,
            step_ratio=step_ratio,
            shot_shape=(n_shots, ny, nx),
            enabled=needs_storage,
        )
        snapshot_allocator = SnapshotAllocator(storage_spec, device)
        direct_snapshot_tensors = snapshot_allocator.group(2, False)
        lambda_store = snapshot_allocator.empty()
        ey_store = snapshot_allocator.empty()
        curl_store = snapshot_allocator.empty()
        native_storage = None

        if needs_storage:
            storage_mode = storage_spec.mode
            compute_stream_handle, _storage_stream_handle, stream_keepalive = (
                _make_tm_storage_streams(device, storage_mode)
            )
            if storage_spec.format != storage_format:
                raise RuntimeError("Mismatched TM2D Born storage format resolution.")
            if storage_mode != STORAGE_DEVICE:
                raise RuntimeError("TM2D Born gradients require device storage.")
            shot_bytes_uncomp = storage_spec.shot_bytes
            # Scattered-field history is only needed by the nonlinear correction.
            direct_snapshot_tensors = snapshot_allocator.group(
                2, background_grad_possible and enable_second_order
            )
            if reuse_background:
                ey_store = cached_ey_store
                curl_store = cached_curl_store
                if n_shots % background_n_shots != 0:
                    raise ValueError(
                        "Direction-batched shots must be a multiple of cached "
                        "background shots."
                    )
                background_receiver_amplitudes.copy_(
                    cached_background_receiver.repeat(
                        1, n_shots // background_n_shots, 1
                    )
                )
            else:
                ey_store = snapshot_allocator.direct(store_ey_needed)
                curl_store = snapshot_allocator.direct(store_curl_needed)
            if capture_background_adjoint:
                lambda_store = snapshot_allocator.direct(True)
            elif reuse_background and cached_lambda_store.numel() > 0:
                lambda_store = cached_lambda_store
            native_storage = make_native_storage(
                {
                    TM2DStorageRole.EY: ey_store,
                    TM2DStorageRole.CURL_H: curl_store,
                    TM2DStorageRole.DIRECT_EY: direct_snapshot_tensors[0],
                    TM2DStorageRole.DIRECT_CURL_H: direct_snapshot_tensors[1],
                    TM2DStorageRole.LAMBDA_EY: lambda_store,
                },
                storage_format=storage_format,
                shot_bytes=shot_bytes_uncomp,
            )
        else:
            compute_stream_handle, _storage_stream_handle, stream_keepalive = (
                _make_tm_storage_streams(device, STORAGE_NONE)
            )

        backward_storage_tensors = [ey_store, curl_store]
        flags = NativePlanFlag(0)
        if ca_batched:
            flags |= NativePlanFlag.CA_BATCHED
        if cb_batched:
            flags |= NativePlanFlag.CB_BATCHED
        if cq_batched:
            flags |= NativePlanFlag.CQ_BATCHED
        if ca.requires_grad:
            flags |= NativePlanFlag.CA_REQUIRES_GRAD
        if cb.requires_grad:
            flags |= NativePlanFlag.CB_REQUIRES_GRAD
        if dca_requires_grad:
            flags |= NativePlanFlag.DCA_REQUIRES_GRAD
        if dcb_requires_grad:
            flags |= NativePlanFlag.DCB_REQUIRES_GRAD
        if store_ey_needed:
            flags |= NativePlanFlag.STORE_EY
        if store_curl_needed:
            flags |= NativePlanFlag.STORE_CURL_H
        if reuse_background:
            flags |= NativePlanFlag.REUSE_BACKGROUND
        if capture_background_adjoint:
            flags |= NativePlanFlag.CAPTURE_BACKGROUND_ADJOINT
        if reuse_background and cached_lambda_store.numel() > 0:
            flags |= NativePlanFlag.REUSE_BACKGROUND_ADJOINT

        native_buffers = make_native_buffer_set(
            {
                TM2DBuffer.CA: ca,
                TM2DBuffer.CB: cb,
                TM2DBuffer.CQ: cq,
                TM2DBuffer.SOURCE: f0,
                TM2DBuffer.DCA: dca,
                TM2DBuffer.DCB: dcb,
                TM2DBuffer.D_SOURCE: df,
                TM2DBuffer.EY: Ey,
                TM2DBuffer.HX: Hx,
                TM2DBuffer.HZ: Hz,
                TM2DBuffer.MEMORY_EY_X: m_Ey_x,
                TM2DBuffer.MEMORY_EY_Z: m_Ey_z,
                TM2DBuffer.MEMORY_HX_Z: m_Hx_z,
                TM2DBuffer.MEMORY_HZ_X: m_Hz_x,
                TM2DBuffer.D_EY: dEy,
                TM2DBuffer.D_HX: dHx,
                TM2DBuffer.D_HZ: dHz,
                TM2DBuffer.D_MEMORY_EY_X: dm_Ey_x,
                TM2DBuffer.D_MEMORY_EY_Z: dm_Ey_z,
                TM2DBuffer.D_MEMORY_HX_Z: dm_Hx_z,
                TM2DBuffer.D_MEMORY_HZ_X: dm_Hz_x,
                TM2DBuffer.D_RECEIVER: receiver_amplitudes,
                TM2DBuffer.BACKGROUND_RECEIVER: background_receiver_amplitudes,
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
        config = make_plan_config(
            dimension=NativeDimension.TM2D,
            operation=NativeOperation.JVP,
            device=backend_device,
            dtype=coeff_dtype,
            stencil=accuracy,
            nt=nt,
            n_shots=n_shots,
            spatial_shape=(ny, nx),
            n_sources_per_shot=n_sources,
            n_receivers_per_shot=n_receivers,
            step_ratio=step_ratio,
            start_t=0,
            pml=(pml_y0, pml_x0, pml_y1, pml_x1),
            reciprocal_spacing=(rdy, rdx),
            dt=dt,
            flags=flags,
            background_n_shots=background_n_shots,
            n_threads=n_threads,
        )
        with NativeExecutionPlan(config) as plan:
            plan.execute_forward(
                native_buffers,
                storage=native_storage,
                workspace=native_workspace,
            )

        ctx_data = {
            "backward_storage_tensors": backward_storage_tensors,
            "storage_mode": storage_mode,
            "storage_format": storage_format,
            "shot_bytes_uncomp": shot_bytes_uncomp,
            "dca_requires_grad": dca_requires_grad,
            "dcb_requires_grad": dcb_requires_grad,
            "df_requires_grad": df_requires_grad,
            "direct_snapshot_tensors": direct_snapshot_tensors,
            "lambda_store": lambda_store,
            "capture_background_adjoint": capture_background_adjoint,
            "reuse_background": reuse_background,
            "reuse_background_adjoint": (
                reuse_background and cached_lambda_store.numel() > 0
            ),
            "enable_second_order": enable_second_order,
            "background_n_shots": background_n_shots,
            "stream_keepalive": stream_keepalive,
            "snapshot_allocator": snapshot_allocator,
        }
        ctx_handle = _register_ctx_handle(ctx_data)
        return (
            dEy,
            dHx,
            dHz,
            dm_Ey_x,
            dm_Ey_z,
            dm_Hx_z,
            dm_Hz_x,
            receiver_amplitudes,
            background_receiver_amplitudes,
            ctx_handle,
        )

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        outputs = output if isinstance(output, tuple) else (output,)
        ctx_handle = outputs[-1]
        if not isinstance(ctx_handle, torch.Tensor):
            raise RuntimeError("BornTMForwardFunc context handle must be a Tensor.")

        ctx_handle_id = int(ctx_handle.item())
        ctx_data = _get_ctx_handle(ctx_handle_id)
        ctx._ctx_handle_id = ctx_handle_id
        backward_storage_tensors = ctx_data["backward_storage_tensors"]
        direct_snapshot_tensors = ctx_data["direct_snapshot_tensors"]

        ctx.save_for_backward(
            inputs[0],  # dca
            inputs[1],  # dcb
            inputs[2],  # ca
            inputs[3],  # cb
            inputs[4],  # cq
            inputs[5],  # f0
            inputs[6],  # df
            inputs[7],  # ay
            inputs[8],  # by
            inputs[9],  # ay_h
            inputs[10],  # by_h
            inputs[11],  # ax
            inputs[12],  # bx
            inputs[13],  # ax_h
            inputs[14],  # bx_h
            inputs[15],  # ky
            inputs[16],  # ky_h
            inputs[17],  # kx
            inputs[18],  # kx_h
            inputs[19],  # sources_i
            inputs[20],  # receivers_i
            *backward_storage_tensors,
            *direct_snapshot_tensors,
            ctx_data["lambda_store"],
        )
        ctx.stream_keepalive = ctx_data["stream_keepalive"]
        ctx.snapshot_allocator = ctx_data["snapshot_allocator"]
        ctx.rdy = inputs[21]
        ctx.rdx = inputs[22]
        ctx.dt = inputs[23]
        ctx.nt = inputs[24]
        ctx.n_shots = inputs[25]
        ctx.ny = inputs[26]
        ctx.nx = inputs[27]
        ctx.n_sources = inputs[28]
        ctx.n_receivers = inputs[29]
        ctx.step_ratio = inputs[30]
        ctx.accuracy = inputs[31]
        ctx.ca_batched = inputs[32]
        ctx.cb_batched = inputs[33]
        ctx.cq_batched = inputs[34]
        ctx.pml_y0 = inputs[35]
        ctx.pml_x0 = inputs[36]
        ctx.pml_y1 = inputs[37]
        ctx.pml_x1 = inputs[38]
        ctx.storage_mode = ctx_data["storage_mode"]
        ctx.storage_format = ctx_data["storage_format"]
        ctx.shot_bytes_uncomp = ctx_data["shot_bytes_uncomp"]
        ctx.dca_requires_grad = ctx_data["dca_requires_grad"]
        ctx.dcb_requires_grad = ctx_data["dcb_requires_grad"]
        ctx.df_requires_grad = ctx_data["df_requires_grad"]
        ctx.capture_background_adjoint = ctx_data["capture_background_adjoint"]
        ctx.reuse_background = ctx_data["reuse_background"]
        ctx.reuse_background_adjoint = ctx_data["reuse_background_adjoint"]
        ctx.enable_second_order = ctx_data["enable_second_order"]
        ctx.background_n_shots = ctx_data["background_n_shots"]
        ctx.background_grad_required = any(ctx.needs_input_grad[i] for i in (2, 3, 5))
        ctx.n_threads = inputs[56]
        ctx.backend_device = inputs[57]
        ctx.n_inputs = len(inputs)

    @staticmethod
    def backward(
        ctx: Any, *grad_outputs: torch.Tensor
    ) -> tuple[torch.Tensor | None, ...]:

        grad_outputs_list = list(grad_outputs)
        if len(grad_outputs_list) == 10:
            grad_outputs_list.pop()

        (
            grad_dEy,
            grad_dHx,
            grad_dHz,
            grad_dm_Ey_x,
            grad_dm_Ey_z,
            grad_dm_Hx_z,
            grad_dm_Hz_x,
            grad_r,
            grad_background_r,
        ) = grad_outputs_list
        del (
            grad_dEy,
            grad_dHx,
            grad_dHz,
            grad_dm_Ey_x,
            grad_dm_Ey_z,
            grad_dm_Hx_z,
            grad_dm_Hz_x,
        )

        (
            dca,
            dcb,
            ca,
            cb,
            cq,
            f0,
            df,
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
            ey_store,
            curl_store,
            dey_store,
            dcurl_store,
            lambda_store,
        ) = ctx.saved_tensors

        device = ca.device
        coeff_dtype = ca.dtype

        bg_ca_requires_grad = ctx.needs_input_grad[2]
        bg_cb_requires_grad = ctx.needs_input_grad[3]
        f0_requires_grad = ctx.needs_input_grad[5]
        model_grad_requested = (
            bg_ca_requires_grad or bg_cb_requires_grad or f0_requires_grad
        )

        receiver_grad_needed = bool(
            grad_r is not None
            and grad_r.numel() > 0
            and torch.count_nonzero(grad_r).item() > 0
        )
        if receiver_grad_needed:
            grad_r = grad_r.contiguous()
        elif ctx.n_receivers > 0:
            grad_r = torch.zeros(
                ctx.nt,
                ctx.n_shots,
                ctx.n_receivers,
                device=device,
                dtype=coeff_dtype,
            )
        else:
            grad_r = torch.empty(0, device=device, dtype=coeff_dtype)

        background_receiver_grad_needed = bool(
            grad_background_r is not None
            and grad_background_r.numel() > 0
            and torch.count_nonzero(grad_background_r).item() > 0
        )
        if background_receiver_grad_needed:
            grad_background_r = grad_background_r.contiguous()
        elif ctx.n_receivers > 0:
            grad_background_r = torch.zeros(
                ctx.nt,
                ctx.n_shots,
                ctx.n_receivers,
                device=device,
                dtype=coeff_dtype,
            )
        else:
            grad_background_r = torch.empty(0, device=device, dtype=coeff_dtype)

        # Only differentiation of the Born receiver output requires the
        # nonlinear-physics correction.  In particular, a Gauss-Newton VJP
        # differentiates the background receiver output and is always handled
        # by the ordinary background adjoint, including direction batches.
        needs_bggrad = model_grad_requested and receiver_grad_needed
        if needs_bggrad and not ctx.enable_second_order:
            raise RuntimeError(
                "The nonlinear-physics VJP was requested from a "
                "Gauss-Newton-only Born execution."
            )
        needs_born_backward = (
            receiver_grad_needed
            and not needs_bggrad
            and (ctx.dca_requires_grad or ctx.dcb_requires_grad or ctx.df_requires_grad)
        )
        needs_background_backward = (
            background_receiver_grad_needed and model_grad_requested
        )
        needs_lambda_workspace = (
            needs_bggrad or needs_born_backward or needs_background_backward
        )
        needs_standard_work = needs_born_backward or (
            needs_background_backward and not needs_bggrad
        )

        if needs_lambda_workspace:
            lambda_ey = _alloc_tm2d_field(ctx=ctx, device=device, dtype=coeff_dtype)
            lambda_hx = torch.zeros_like(lambda_ey)
            lambda_hz = torch.zeros_like(lambda_ey)
            m_lambda_ey_x = torch.zeros_like(lambda_ey)
            m_lambda_ey_z = torch.zeros_like(lambda_ey)
            m_lambda_hx_z = torch.zeros_like(lambda_ey)
            m_lambda_hz_x = torch.zeros_like(lambda_ey)
            if needs_standard_work:
                work_x = torch.zeros_like(lambda_ey)
                work_z = torch.zeros_like(lambda_ey)
            else:
                work_x = torch.empty(0, device=device, dtype=coeff_dtype)
                work_z = torch.empty(0, device=device, dtype=coeff_dtype)
        else:
            lambda_ey = torch.empty(0, device=device, dtype=coeff_dtype)
            lambda_hx = torch.empty(0, device=device, dtype=coeff_dtype)
            lambda_hz = torch.empty(0, device=device, dtype=coeff_dtype)
            m_lambda_ey_x = torch.empty(0, device=device, dtype=coeff_dtype)
            m_lambda_ey_z = torch.empty(0, device=device, dtype=coeff_dtype)
            m_lambda_hx_z = torch.empty(0, device=device, dtype=coeff_dtype)
            m_lambda_hz_x = torch.empty(0, device=device, dtype=coeff_dtype)
            work_x = torch.empty(0, device=device, dtype=coeff_dtype)
            work_z = torch.empty(0, device=device, dtype=coeff_dtype)
        if needs_bggrad:
            adjoint_memory_scratch = torch.empty(
                (8, *lambda_ey.shape), device=device, dtype=coeff_dtype
            )
        elif needs_background_backward:
            adjoint_memory_scratch = torch.empty(
                (4, *lambda_ey.shape), device=device, dtype=coeff_dtype
            )
        else:
            adjoint_memory_scratch = torch.empty(0, device=device, dtype=coeff_dtype)

        if (receiver_grad_needed or needs_bggrad) and ctx.n_sources > 0:
            grad_f = torch.zeros(
                ctx.nt, ctx.n_shots, ctx.n_sources, device=device, dtype=coeff_dtype
            )
        else:
            grad_f = torch.empty(0, device=device, dtype=coeff_dtype)

        if needs_bggrad or ctx.dca_requires_grad:
            grad_dca = (
                torch.zeros(
                    ctx.n_shots, ctx.ny, ctx.nx, device=device, dtype=coeff_dtype
                )
                if ctx.ca_batched
                else torch.zeros(ctx.ny, ctx.nx, device=device, dtype=coeff_dtype)
            )
            grad_dca_shot = torch.zeros(
                ctx.n_shots, ctx.ny, ctx.nx, device=device, dtype=coeff_dtype
            )
        else:
            grad_dca = torch.empty(0, device=device, dtype=coeff_dtype)
            grad_dca_shot = torch.empty(0, device=device, dtype=coeff_dtype)

        if needs_bggrad or ctx.dcb_requires_grad:
            grad_dcb = (
                torch.zeros(
                    ctx.n_shots, ctx.ny, ctx.nx, device=device, dtype=coeff_dtype
                )
                if ctx.cb_batched
                else torch.zeros(ctx.ny, ctx.nx, device=device, dtype=coeff_dtype)
            )
            grad_dcb_shot = torch.zeros(
                ctx.n_shots, ctx.ny, ctx.nx, device=device, dtype=coeff_dtype
            )
        else:
            grad_dcb = torch.empty(0, device=device, dtype=coeff_dtype)
            grad_dcb_shot = torch.empty(0, device=device, dtype=coeff_dtype)

        if model_grad_requested and (needs_bggrad or needs_background_backward):
            grad_ca = (
                torch.zeros(
                    ctx.n_shots, ctx.ny, ctx.nx, device=device, dtype=coeff_dtype
                )
                if ctx.ca_batched
                else torch.zeros(ctx.ny, ctx.nx, device=device, dtype=coeff_dtype)
            )
            grad_cb = (
                torch.zeros(
                    ctx.n_shots, ctx.ny, ctx.nx, device=device, dtype=coeff_dtype
                )
                if ctx.cb_batched
                else torch.zeros(ctx.ny, ctx.nx, device=device, dtype=coeff_dtype)
            )
        else:
            grad_ca = torch.empty(0, device=device, dtype=coeff_dtype)
            grad_cb = torch.empty(0, device=device, dtype=coeff_dtype)

        if bg_ca_requires_grad and (needs_bggrad or needs_background_backward):
            grad_ca_shot = torch.zeros(
                ctx.n_shots, ctx.ny, ctx.nx, device=device, dtype=coeff_dtype
            )
        else:
            grad_ca_shot = torch.empty(0, device=device, dtype=coeff_dtype)

        if bg_cb_requires_grad and (needs_bggrad or needs_background_backward):
            grad_cb_shot = torch.zeros(
                ctx.n_shots, ctx.ny, ctx.nx, device=device, dtype=coeff_dtype
            )
        else:
            grad_cb_shot = torch.empty(0, device=device, dtype=coeff_dtype)

        if (
            f0_requires_grad
            and (needs_bggrad or needs_background_backward)
            and ctx.n_sources > 0
        ):
            grad_f0 = torch.zeros(
                ctx.nt, ctx.n_shots, ctx.n_sources, device=device, dtype=coeff_dtype
            )
        else:
            grad_f0 = torch.empty(0, device=device, dtype=coeff_dtype)

        store_ey_needed = ctx.dca_requires_grad or model_grad_requested
        store_curl_needed = ctx.dcb_requires_grad or model_grad_requested

        compute_stream_handle, _storage_stream_handle, stream_keepalive = (
            _make_tm_storage_streams(device, ctx.storage_mode)
        )
        ctx.stream_keepalive = stream_keepalive
        native_storage = make_native_storage(
            {
                TM2DStorageRole.EY: ey_store,
                TM2DStorageRole.CURL_H: curl_store,
                TM2DStorageRole.DIRECT_EY: dey_store,
                TM2DStorageRole.DIRECT_CURL_H: dcurl_store,
                TM2DStorageRole.LAMBDA_EY: lambda_store,
            },
            storage_format=ctx.storage_format,
            shot_bytes=ctx.shot_bytes_uncomp,
        )

        flags = NativePlanFlag(0)
        if ctx.ca_batched:
            flags |= NativePlanFlag.CA_BATCHED
        if ctx.cb_batched:
            flags |= NativePlanFlag.CB_BATCHED
        if ctx.cq_batched:
            flags |= NativePlanFlag.CQ_BATCHED
        if bg_ca_requires_grad:
            flags |= NativePlanFlag.CA_REQUIRES_GRAD
        if bg_cb_requires_grad:
            flags |= NativePlanFlag.CB_REQUIRES_GRAD
        if ctx.dca_requires_grad:
            flags |= NativePlanFlag.DCA_REQUIRES_GRAD
        if ctx.dcb_requires_grad:
            flags |= NativePlanFlag.DCB_REQUIRES_GRAD
        if store_ey_needed:
            flags |= NativePlanFlag.STORE_EY
        if store_curl_needed:
            flags |= NativePlanFlag.STORE_CURL_H
        if ctx.reuse_background:
            flags |= NativePlanFlag.REUSE_BACKGROUND
        if ctx.capture_background_adjoint:
            flags |= NativePlanFlag.CAPTURE_BACKGROUND_ADJOINT
        if ctx.reuse_background_adjoint:
            flags |= NativePlanFlag.REUSE_BACKGROUND_ADJOINT

        common_buffers = {
            TM2DBuffer.CA: ca,
            TM2DBuffer.CB: cb,
            TM2DBuffer.CQ: cq,
            TM2DBuffer.SOURCE: f0,
            TM2DBuffer.DCA: dca,
            TM2DBuffer.DCB: dcb,
            TM2DBuffer.D_SOURCE: df,
            TM2DBuffer.GRAD_RECEIVER: grad_r,
            TM2DBuffer.GRAD_BACKGROUND_RECEIVER: grad_background_r,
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

        def execute_native_vjp(
            operation: NativeOperation,
            buffer_values: dict,
            workspace_values: dict,
        ) -> None:
            config = make_plan_config(
                dimension=NativeDimension.TM2D,
                operation=operation,
                device=ctx.backend_device,
                dtype=coeff_dtype,
                stencil=ctx.accuracy,
                nt=ctx.nt,
                n_shots=ctx.n_shots,
                spatial_shape=(ctx.ny, ctx.nx),
                n_sources_per_shot=ctx.n_sources,
                n_receivers_per_shot=ctx.n_receivers,
                step_ratio=ctx.step_ratio,
                start_t=ctx.nt,
                pml=(ctx.pml_y0, ctx.pml_x0, ctx.pml_y1, ctx.pml_x1),
                reciprocal_spacing=(ctx.rdy, ctx.rdx),
                dt=ctx.dt,
                flags=flags,
                background_n_shots=ctx.background_n_shots,
                n_threads=ctx.n_threads,
            )
            buffers = make_native_buffer_set(common_buffers | buffer_values)
            workspace = make_native_workspace(
                workspace_values, stream=compute_stream_handle
            )
            with NativeExecutionPlan(config) as plan:
                plan.execute_vjp(
                    buffers,
                    storage=native_storage,
                    workspace=workspace,
                )

        if needs_background_backward and not needs_bggrad:
            _zero_tensors_(
                lambda_ey,
                lambda_hx,
                lambda_hz,
                m_lambda_ey_x,
                m_lambda_ey_z,
                m_lambda_hx_z,
                m_lambda_hz_x,
                work_x,
                work_z,
            )
            if not ctx.ca_batched:
                _zero_tensors_(grad_ca_shot)
            if not ctx.cb_batched:
                _zero_tensors_(grad_cb_shot)
            execute_native_vjp(
                NativeOperation.VJP,
                {
                    TM2DBuffer.GRAD_RECEIVER: grad_background_r,
                    TM2DBuffer.GRAD_BACKGROUND_RECEIVER: grad_background_r,
                    TM2DBuffer.LAMBDA_EY: lambda_ey,
                    TM2DBuffer.LAMBDA_HX: lambda_hx,
                    TM2DBuffer.LAMBDA_HZ: lambda_hz,
                    TM2DBuffer.MEMORY_LAMBDA_EY_X: m_lambda_ey_x,
                    TM2DBuffer.MEMORY_LAMBDA_EY_Z: m_lambda_ey_z,
                    TM2DBuffer.MEMORY_LAMBDA_HX_Z: m_lambda_hx_z,
                    TM2DBuffer.MEMORY_LAMBDA_HZ_X: m_lambda_hz_x,
                    TM2DBuffer.GRAD_SOURCE: grad_f0,
                    TM2DBuffer.GRAD_BACKGROUND_SOURCE: grad_f0,
                    TM2DBuffer.GRAD_CA: grad_ca,
                    TM2DBuffer.GRAD_CB: grad_cb,
                },
                {
                    TM2DWorkspaceRole.ADJOINT_MEMORY: adjoint_memory_scratch,
                    TM2DWorkspaceRole.GRAD_CA_PER_SHOT: grad_ca_shot,
                    TM2DWorkspaceRole.GRAD_CB_PER_SHOT: grad_cb_shot,
                },
            )
            # Batched coefficient gradients are already per-shot outputs.
            if ctx.ca_batched and bg_ca_requires_grad:
                grad_ca = grad_ca_shot
            if ctx.cb_batched and bg_cb_requires_grad:
                grad_cb = grad_cb_shot

        if needs_bggrad:
            bg_eta_ey = torch.empty_like(lambda_ey)
            bg_eta_hx = torch.empty_like(lambda_hx)
            bg_eta_hz = torch.empty_like(lambda_hz)
            m_eta_ey_x = torch.empty_like(lambda_ey)
            m_eta_ey_z = torch.empty_like(lambda_ey)
            m_eta_hx_z = torch.empty_like(lambda_ey)
            m_eta_hz_x = torch.empty_like(lambda_ey)
            eta_source_old = torch.empty_like(lambda_ey)
            work_eta_x = torch.empty_like(lambda_ey)
            work_eta_z = torch.empty_like(lambda_ey)
            if not ctx.ca_batched:
                _zero_tensors_(grad_ca_shot, grad_dca_shot)
            if not ctx.cb_batched:
                _zero_tensors_(grad_cb_shot, grad_dcb_shot)
            execute_native_vjp(
                NativeOperation.SECOND_VJP,
                {
                    TM2DBuffer.LAMBDA_EY: lambda_ey,
                    TM2DBuffer.LAMBDA_HX: lambda_hx,
                    TM2DBuffer.LAMBDA_HZ: lambda_hz,
                    TM2DBuffer.ETA_EY: bg_eta_ey,
                    TM2DBuffer.ETA_HX: bg_eta_hx,
                    TM2DBuffer.ETA_HZ: bg_eta_hz,
                    TM2DBuffer.GRAD_BACKGROUND_SOURCE: grad_f0,
                    TM2DBuffer.GRAD_SOURCE: grad_f,
                    TM2DBuffer.GRAD_CA: grad_ca,
                    TM2DBuffer.GRAD_CB: grad_cb,
                    TM2DBuffer.GRAD_DCA: grad_dca,
                    TM2DBuffer.GRAD_DCB: grad_dcb,
                    TM2DBuffer.MEMORY_LAMBDA_EY_X: m_lambda_ey_x,
                    TM2DBuffer.MEMORY_LAMBDA_EY_Z: m_lambda_ey_z,
                    TM2DBuffer.MEMORY_LAMBDA_HX_Z: m_lambda_hx_z,
                    TM2DBuffer.MEMORY_LAMBDA_HZ_X: m_lambda_hz_x,
                    TM2DBuffer.MEMORY_ETA_EY_X: m_eta_ey_x,
                    TM2DBuffer.MEMORY_ETA_EY_Z: m_eta_ey_z,
                    TM2DBuffer.MEMORY_ETA_HX_Z: m_eta_hx_z,
                    TM2DBuffer.MEMORY_ETA_HZ_X: m_eta_hz_x,
                },
                {
                    TM2DWorkspaceRole.ADJOINT_MEMORY: adjoint_memory_scratch,
                    TM2DWorkspaceRole.GRAD_CA_PER_SHOT: grad_ca_shot,
                    TM2DWorkspaceRole.GRAD_CB_PER_SHOT: grad_cb_shot,
                    TM2DWorkspaceRole.GRAD_DCA_PER_SHOT: grad_dca_shot,
                    TM2DWorkspaceRole.GRAD_DCB_PER_SHOT: grad_dcb_shot,
                    TM2DWorkspaceRole.ETA_SOURCE_OLD: eta_source_old,
                    TM2DWorkspaceRole.WORK_ETA_X: work_eta_x,
                    TM2DWorkspaceRole.WORK_ETA_Z: work_eta_z,
                },
            )
        elif needs_born_backward:
            _zero_tensors_(
                lambda_ey,
                lambda_hx,
                lambda_hz,
                m_lambda_ey_x,
                m_lambda_ey_z,
                m_lambda_hx_z,
                m_lambda_hz_x,
                work_x,
                work_z,
                grad_dca_shot,
                grad_dcb_shot,
            )
            execute_native_vjp(
                NativeOperation.JVP,
                {
                    TM2DBuffer.LAMBDA_EY: lambda_ey,
                    TM2DBuffer.LAMBDA_HX: lambda_hx,
                    TM2DBuffer.LAMBDA_HZ: lambda_hz,
                    TM2DBuffer.MEMORY_LAMBDA_EY_X: m_lambda_ey_x,
                    TM2DBuffer.MEMORY_LAMBDA_EY_Z: m_lambda_ey_z,
                    TM2DBuffer.MEMORY_LAMBDA_HX_Z: m_lambda_hx_z,
                    TM2DBuffer.MEMORY_LAMBDA_HZ_X: m_lambda_hz_x,
                    TM2DBuffer.GRAD_SOURCE: grad_f,
                    TM2DBuffer.GRAD_DCA: grad_dca,
                    TM2DBuffer.GRAD_DCB: grad_dcb,
                },
                {
                    TM2DWorkspaceRole.GRAD_DCA_PER_SHOT: grad_dca_shot,
                    TM2DWorkspaceRole.GRAD_DCB_PER_SHOT: grad_dcb_shot,
                    TM2DWorkspaceRole.WORK_X: work_x,
                    TM2DWorkspaceRole.WORK_Z: work_z,
                },
            )

        if ctx.dca_requires_grad and not ctx.ca_batched:
            grad_dca = grad_dca.unsqueeze(0)
        if ctx.dcb_requires_grad and not ctx.cb_batched:
            grad_dcb = grad_dcb.unsqueeze(0)
        if bg_ca_requires_grad and not ctx.ca_batched:
            grad_ca = grad_ca.unsqueeze(0)
        if bg_cb_requires_grad and not ctx.cb_batched:
            grad_cb = grad_cb.unsqueeze(0)

        grads: list[torch.Tensor | None] = [None] * ctx.n_inputs
        grads[0] = grad_dca if ctx.dca_requires_grad else None
        grads[1] = grad_dcb if ctx.dcb_requires_grad else None
        grads[2] = grad_ca if bg_ca_requires_grad else None
        grads[3] = grad_cb if bg_cb_requires_grad else None
        grads[5] = (
            grad_f0.reshape(ctx.nt * ctx.n_shots * ctx.n_sources)
            if f0_requires_grad and ctx.n_sources > 0
            else None
        )
        grads[6] = (
            grad_f.reshape(ctx.nt * ctx.n_shots * ctx.n_sources)
            if ctx.df_requires_grad and ctx.n_sources > 0 and grad_f.numel() > 0
            else None
        )

        _release_ctx_handle(getattr(ctx, "_ctx_handle_id", None))
        return tuple(grads)


def tm2d_receiver_hvp_naive(
    epsilon: torch.Tensor,
    sigma: torch.Tensor,
    mu: torch.Tensor,
    *,
    vepsilon: torch.Tensor | None = None,
    vsigma: torch.Tensor | None = None,
    grid_spacing: float | Sequence[float],
    dt: float,
    source_amplitude: torch.Tensor | None,
    source_location: torch.Tensor | None,
    receiver_location: torch.Tensor | None,
    observed_data: torch.Tensor,
    misfit_fn: ReceiverMisfit,
    stencil: int = 2,
    pml_width: int | Sequence[int] = 20,
    max_vel: float | None = None,
    nt: int | None = None,
    model_gradient_sampling_interval: int = 1,
    linearize_source: bool = True,
    hessian_mode: str = "full",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference TM2D receiver-space HVP on the Python Maxwell/Born path."""
    if vepsilon is None and vsigma is None:
        raise ValueError("At least one of vepsilon or vsigma must be provided.")
    model_gradient_sampling_interval = validate_model_gradient_sampling_interval(
        model_gradient_sampling_interval
    )
    if model_gradient_sampling_interval > 1:
        raise NotImplementedError(
            "Python TM2D HVP currently requires "
            "model_gradient_sampling_interval in {0, 1}."
        )

    from .tm2d_born import borntm

    epsilon_req = _clone_param(epsilon)
    sigma_req = _clone_param(sigma)
    mu_fixed = mu.detach()
    if vepsilon is None:
        vepsilon = torch.zeros_like(epsilon_req)
    if vsigma is None:
        vsigma = torch.zeros_like(sigma_req)

    born_outputs = borntm(
        epsilon_req,
        sigma_req,
        mu_fixed,
        grid_spacing=grid_spacing,
        dt=dt,
        source_amplitude=source_amplitude,
        source_location=source_location,
        receiver_location=receiver_location,
        bg_receiver_location=receiver_location,
        depsilon=vepsilon,
        dsigma=vsigma,
        stencil=stencil,
        pml_width=pml_width,
        max_vel=max_vel,
        nt=nt,
        linearize_source=linearize_source,
        python_backend=True,
    )
    predicted_data = born_outputs[-2]
    delta_predicted_data = born_outputs[-1]
    hvp_epsilon, hvp_sigma = _directional_receiver_hvp(
        params=(epsilon_req, sigma_req),
        observed_data=observed_data,
        misfit_fn=misfit_fn,
        predicted_data=predicted_data,
        delta_predicted_data=delta_predicted_data,
        hessian_mode=hessian_mode,
    )
    return hvp_epsilon, hvp_sigma


def tm2d_receiver_hvp_native(
    epsilon: torch.Tensor,
    sigma: torch.Tensor,
    mu: torch.Tensor,
    *,
    vepsilon: torch.Tensor | None = None,
    vsigma: torch.Tensor | None = None,
    grid_spacing: float | Sequence[float],
    dt: float,
    source_amplitude: torch.Tensor | None,
    source_location: torch.Tensor | None,
    receiver_location: torch.Tensor | None,
    observed_data: torch.Tensor,
    misfit_fn: ReceiverMisfit,
    stencil: int = 2,
    pml_width: int | Sequence[int] = 0,
    max_vel: float | None = None,
    nt: int | None = None,
    model_gradient_sampling_interval: int = 1,
    linearize_source: bool = True,
    hessian_mode: str = "full",
    data_gradient: torch.Tensor | None = None,
    storage_mode: str = "device",
    storage_compression: bool | str | None = None,
    storage_bytes_limit_device: int | None = None,
    n_threads: int | None = None,
    background_cache: dict[str, Any] | None = None,
    capture_background_cache: bool = False,
) -> (
    tuple[torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, dict[str, Any]]
):
    """Apply a native TM2D receiver-space HVP.

    Gauss-Newton uses only the tangent forward and ordinary background
    adjoint.  Full mode enables the fused incremental-adjoint correction.
    """
    from ..grid_utils import _normalize_pml_width_2d
    from .tm2d_born_cuda import borntm_c_cuda

    if vepsilon is None and vsigma is None:
        raise ValueError("At least one of vepsilon or vsigma must be provided.")
    model_gradient_sampling_interval = validate_model_gradient_sampling_interval(
        model_gradient_sampling_interval
    )
    if epsilon.device.type not in {"cpu", "cuda"}:
        raise NotImplementedError(
            "Native TM2D HVP currently supports cpu and cuda devices only."
        )
    if epsilon.device.type == "cpu" and model_gradient_sampling_interval > 1:
        raise NotImplementedError(
            "Native TM2D HVP on CPU currently requires "
            "model_gradient_sampling_interval in {0, 1}."
        )
    _normalize_pml_width_2d(pml_width)
    if hessian_mode not in {"full", "gauss_newton", "second_order"}:
        raise ValueError(
            "hessian_mode must be 'full', 'gauss_newton', or "
            f"'second_order', but got {hessian_mode!r}."
        )
    if hessian_mode in {"full", "second_order"} and storage_mode != "device":
        raise NotImplementedError(
            "Native TM2D full HVP currently requires storage_mode='device'."
        )

    epsilon_req = _clone_param(epsilon)
    sigma_req = _clone_param(sigma)
    mu_fixed = mu.detach()
    if vepsilon is None:
        vepsilon = torch.zeros_like(epsilon_req)
    if vsigma is None:
        vsigma = torch.zeros_like(sigma_req)
    if storage_compression is None:
        storage_compression = (
            "bf16"
            if epsilon_req.device.type == "cuda" and epsilon_req.dtype == torch.float32
            else False
        )

    born_outputs = borntm_c_cuda(
        epsilon_req,
        sigma_req,
        mu_fixed,
        vepsilon,
        vsigma,
        grid_spacing=grid_spacing,
        dt=dt,
        source_amplitude=source_amplitude,
        source_location=source_location,
        receiver_location=receiver_location,
        stencil=stencil,
        pml_width=pml_width,
        max_vel=max_vel,
        Ey_0=None,
        Hx_0=None,
        Hz_0=None,
        m_Ey_x_0=None,
        m_Ey_z_0=None,
        m_Hx_z_0=None,
        m_Hz_x_0=None,
        dEy_0=None,
        dHx_0=None,
        dHz_0=None,
        dm_Ey_x_0=None,
        dm_Ey_z_0=None,
        dm_Hx_z_0=None,
        dm_Hz_x_0=None,
        nt=nt,
        model_gradient_sampling_interval=model_gradient_sampling_interval,
        linearize_source=linearize_source,
        storage_mode=storage_mode,
        storage_compression=storage_compression,
        storage_bytes_limit_device=storage_bytes_limit_device,
        n_threads=n_threads,
        return_background_receiver_amplitudes=True,
        background_cache=background_cache,
        capture_background_cache=capture_background_cache,
        capture_background_adjoint=(
            capture_background_cache and hessian_mode in {"full", "second_order"}
        ),
        enable_second_order=hessian_mode in {"full", "second_order"},
    )
    captured_cache = born_outputs[-1] if capture_background_cache else None
    data_offset = 1 if capture_background_cache else 0
    delta_predicted_data = born_outputs[-2 - data_offset]
    predicted_data = born_outputs[-1 - data_offset]
    hvp_epsilon, hvp_sigma = _directional_receiver_hvp(
        params=(epsilon_req, sigma_req),
        observed_data=observed_data,
        misfit_fn=misfit_fn,
        predicted_data=predicted_data,
        delta_predicted_data=delta_predicted_data,
        hessian_mode=hessian_mode,
        data_gradient=data_gradient,
    )
    if capture_background_cache:
        if not isinstance(captured_cache, dict):
            raise RuntimeError("Native TM2D HVP did not return a background cache.")
        return hvp_epsilon, hvp_sigma, captured_cache
    return hvp_epsilon, hvp_sigma


def tm2d_receiver_gn_hvp_native(
    *args: Any,
    **kwargs: Any,
) -> (
    tuple[torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, dict[str, Any]]
):
    """Apply ``J.T @ Phi'' @ J`` through the GN-only native path."""
    kwargs["hessian_mode"] = "gauss_newton"
    return tm2d_receiver_hvp_native(*args, **kwargs)


def tm2d_receiver_full_hvp_native(
    *args: Any,
    **kwargs: Any,
) -> (
    tuple[torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, dict[str, Any]]
):
    """Apply the full HVP through the fused incremental-adjoint path."""
    kwargs["hessian_mode"] = "full"
    return tm2d_receiver_hvp_native(*args, **kwargs)


def tm2d_receiver_second_order_vjp_native(
    *args: Any,
    data_gradient: torch.Tensor,
    **kwargs: Any,
) -> (
    tuple[torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, dict[str, Any]]
):
    """Apply only ``(D J[v]).T @ data_gradient``.

    This uses the same incremental-adjoint kernel as full HVP but bypasses the
    receiver data-Hessian term.
    """
    if not isinstance(data_gradient, torch.Tensor):
        raise TypeError("data_gradient must be a torch.Tensor.")

    kwargs["observed_data"] = torch.empty(
        0,
        device=data_gradient.device,
        dtype=data_gradient.dtype,
    )
    kwargs["misfit_fn"] = lambda *_args: torch.empty(
        0,
        device=data_gradient.device,
        dtype=data_gradient.dtype,
    )
    kwargs["hessian_mode"] = "second_order"
    kwargs["data_gradient"] = data_gradient
    return tm2d_receiver_hvp_native(*args, **kwargs)


__all__ = [
    "BornTMForwardFunc",
    "tm2d_receiver_hvp_naive",
    "tm2d_receiver_full_hvp_native",
    "tm2d_receiver_gn_hvp_native",
    "tm2d_receiver_hvp_native",
    "tm2d_receiver_second_order_vjp_native",
]
