from typing import Any

import torch

from ..callbacks import CallbackState
from ..grid_utils import _CompactCPMLLayout
from ..native_execution import (
    EM3DBuffer,
    EM3DStorageRole,
    EM3DWorkspaceRole,
    NativeDimension,
    NativeExecutionPlan,
    NativeOperation,
    NativePlanFlag,
    make_native_buffer_set,
    make_native_storage,
    make_native_workspace,
    make_plan_config,
    native_prepare_material,
    native_prepare_source,
    native_source_vjp,
)
from ..storage import SnapshotAllocator, resolve_snapshot_storage
from .common import _make_compute_stream


class Maxwell3DForwardFunc(torch.autograd.Function):
    """Autograd function for 3D C/CUDA backend propagation."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        epsilon: torch.Tensor,
        sigma: torch.Tensor,
        mu: torch.Tensor,
        source_amplitude: torch.Tensor,
        profiles: tuple[torch.Tensor, ...],
        indices: tuple[torch.Tensor, torch.Tensor],
        wavefields: tuple[torch.Tensor, ...],
        meta: dict[str, Any],
    ) -> tuple[torch.Tensor, ...]:

        (
            az,
            bz,
            az_h,
            bz_h,
            ay,
            by,
            ay_h,
            by_h,
            ax,
            bx,
            ax_h,
            bx_h,
            kz,
            kz_h,
            ky,
            ky_h,
            kx,
            kx_h,
        ) = profiles
        sources_i, receivers_i = indices
        (
            Ex,
            Ey,
            Ez,
            Hx,
            Hy,
            Hz,
            m_hz_y,
            m_hy_z,
            m_hx_z,
            m_hz_x,
            m_hy_x,
            m_hx_y,
            m_ey_z,
            m_ez_y,
            m_ez_x,
            m_ex_z,
            m_ex_y,
            m_ey_x,
        ) = wavefields

        device = epsilon.device
        dtype = epsilon.dtype
        ca = torch.empty_like(epsilon)
        cb = torch.empty_like(epsilon)
        cq = torch.empty_like(epsilon)

        nt = int(meta["nt"])
        n_shots = int(meta["n_shots"])
        nz = int(meta["nz"])
        ny = int(meta["ny"])
        nx = int(meta["nx"])
        n_sources = int(meta["n_sources"])
        n_receivers = int(meta["n_receivers"])
        step_ratio = int(meta["step_ratio"])
        accuracy = int(meta["accuracy"])
        pml_z0 = int(meta["pml_z0"])
        pml_y0 = int(meta["pml_y0"])
        pml_x0 = int(meta["pml_x0"])
        pml_z1 = int(meta["pml_z1"])
        pml_y1 = int(meta["pml_y1"])
        pml_x1 = int(meta["pml_x1"])
        source_component_idx = int(meta["source_component_idx"])
        receiver_component_idx = int(meta["receiver_component_idx"])
        n_threads = int(meta["n_threads"])
        callback_frequency = int(meta["callback_frequency"])
        forward_callback = meta["forward_callback"]
        models = meta["models"]
        fd_pad = meta["fd_pad"]
        pml_width = meta["pml_width"]
        grid_spacing = meta["grid_spacing"]
        dt = float(meta["dt"])
        model_batched = bool(meta.get("model_batched", False))
        ca_batched = model_batched
        cb_batched = model_batched
        cq_batched = model_batched

        compact_layout = _CompactCPMLLayout(
            n_shots,
            (nz, ny, nx),
            ((pml_z0, pml_z1), (pml_y0, pml_y1), (pml_x0, pml_x1)),
        )

        def callback_pml_state(state: torch.Tensor, axis: int) -> torch.Tensor:
            return (
                compact_layout.unpack(state, axis) if device.type == "cuda" else state
            )

        epsilon_requires_grad = bool(epsilon.requires_grad)
        sigma_requires_grad = bool(sigma.requires_grad)
        source_requires_grad = bool(source_amplitude.requires_grad)
        model_requires_grad = epsilon_requires_grad or sigma_requires_grad
        ca_requires_grad = epsilon_requires_grad
        cb_requires_grad = sigma_requires_grad
        if not (model_requires_grad or source_requires_grad):
            raise RuntimeError(
                "Maxwell3DForwardFunc requires at least one differentiable physical "
                "model or source-amplitude input."
            )

        if n_receivers > 0:
            receiver_amplitudes = torch.zeros(
                nt, n_shots, n_receivers, device=device, dtype=dtype
            )
        else:
            receiver_amplitudes = torch.empty(0, device=device, dtype=dtype)

        step_ratio = max(1, step_ratio)
        storage_mode_str = str(meta["storage_mode_str"]).lower()
        storage_spec = resolve_snapshot_storage(
            storage_mode=storage_mode_str,
            storage_compression=meta["storage_compression"],
            dtype=dtype,
            device=device,
            nt=nt,
            step_ratio=step_ratio,
            shot_shape=(n_shots, nz, ny, nx),
        )
        storage_format = storage_spec.format
        shot_bytes_uncomp = storage_spec.shot_bytes
        compute_stream_handle, stream_keepalive = _make_compute_stream(device)
        native_prepare_material(
            dimension=NativeDimension.EM3D,
            stencil=accuracy,
            epsilon=epsilon,
            sigma=sigma,
            mu=mu,
            ca=ca,
            cb=cb,
            cq=cq,
            dt=dt,
            stream=compute_stream_handle,
        )
        if n_sources > 0 and source_amplitude.numel() > 0:
            source_amplitudes_scaled = torch.empty_like(source_amplitude)
            native_prepare_source(
                dimension=NativeDimension.EM3D,
                stencil=accuracy,
                source=source_amplitude,
                cb=cb,
                source_index=sources_i,
                source_term=source_amplitudes_scaled,
                source_scale=float(meta["source_coeff"]),
                nt=nt,
                n_shots=n_shots,
                n_sources_per_shot=n_sources,
                model_numel=nz * ny * nx,
                cb_batched=cb_batched,
                stream=compute_stream_handle,
            )
        else:
            source_amplitudes_scaled = torch.empty(0, device=device, dtype=dtype)
        snapshot_allocator = SnapshotAllocator(storage_spec, device)
        store_ex = snapshot_allocator.direct(ca_requires_grad)
        store_ey = snapshot_allocator.direct(ca_requires_grad)
        store_ez = snapshot_allocator.direct(ca_requires_grad)
        store_curl_x = snapshot_allocator.direct(cb_requires_grad)
        store_curl_y = snapshot_allocator.direct(cb_requires_grad)
        store_curl_z = snapshot_allocator.direct(cb_requires_grad)
        native_storage = make_native_storage(
            {
                EM3DStorageRole.EX: store_ex,
                EM3DStorageRole.EY: store_ey,
                EM3DStorageRole.EZ: store_ez,
                EM3DStorageRole.CURL_X: store_curl_x,
                EM3DStorageRole.CURL_Y: store_curl_y,
                EM3DStorageRole.CURL_Z: store_curl_z,
            },
            storage_format=storage_format,
            shot_bytes=shot_bytes_uncomp,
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
                EM3DBuffer.CA: ca,
                EM3DBuffer.CB: cb,
                EM3DBuffer.CQ: cq,
                EM3DBuffer.SOURCE: source_amplitudes_scaled,
                EM3DBuffer.EX: Ex,
                EM3DBuffer.EY: Ey,
                EM3DBuffer.EZ: Ez,
                EM3DBuffer.HX: Hx,
                EM3DBuffer.HY: Hy,
                EM3DBuffer.HZ: Hz,
                EM3DBuffer.MEMORY_HZ_Y: m_hz_y,
                EM3DBuffer.MEMORY_HY_Z: m_hy_z,
                EM3DBuffer.MEMORY_HX_Z: m_hx_z,
                EM3DBuffer.MEMORY_HZ_X: m_hz_x,
                EM3DBuffer.MEMORY_HY_X: m_hy_x,
                EM3DBuffer.MEMORY_HX_Y: m_hx_y,
                EM3DBuffer.MEMORY_EY_Z: m_ey_z,
                EM3DBuffer.MEMORY_EZ_Y: m_ez_y,
                EM3DBuffer.MEMORY_EZ_X: m_ez_x,
                EM3DBuffer.MEMORY_EX_Z: m_ex_z,
                EM3DBuffer.MEMORY_EX_Y: m_ex_y,
                EM3DBuffer.MEMORY_EY_X: m_ey_x,
                EM3DBuffer.RECEIVER: receiver_amplitudes,
                EM3DBuffer.CPML_AZ: az,
                EM3DBuffer.CPML_BZ: bz,
                EM3DBuffer.CPML_AZH: az_h,
                EM3DBuffer.CPML_BZH: bz_h,
                EM3DBuffer.CPML_AY: ay,
                EM3DBuffer.CPML_BY: by,
                EM3DBuffer.CPML_AYH: ay_h,
                EM3DBuffer.CPML_BYH: by_h,
                EM3DBuffer.CPML_AX: ax,
                EM3DBuffer.CPML_BX: bx,
                EM3DBuffer.CPML_AXH: ax_h,
                EM3DBuffer.CPML_BXH: bx_h,
                EM3DBuffer.CPML_KZ: kz,
                EM3DBuffer.CPML_KZH: kz_h,
                EM3DBuffer.CPML_KY: ky,
                EM3DBuffer.CPML_KYH: ky_h,
                EM3DBuffer.CPML_KX: kx,
                EM3DBuffer.CPML_KXH: kx_h,
                EM3DBuffer.SOURCE_INDEX: sources_i,
                EM3DBuffer.RECEIVER_INDEX: receivers_i,
            }
        )
        native_workspace = make_native_workspace({}, stream=compute_stream_handle)

        effective_callback_freq = nt if forward_callback is None else callback_frequency
        if effective_callback_freq <= 0:
            effective_callback_freq = nt if nt > 0 else 1

        for step in range(0, nt, effective_callback_freq):
            if forward_callback is not None:
                forward_callback(
                    CallbackState(
                        dt=dt,
                        step=step,
                        nt=nt,
                        wavefields={
                            "Ex": Ex,
                            "Ey": Ey,
                            "Ez": Ez,
                            "Hx": Hx,
                            "Hy": Hy,
                            "Hz": Hz,
                            "m_hz_y": callback_pml_state(m_hz_y, 1),
                            "m_hy_z": callback_pml_state(m_hy_z, 0),
                            "m_hx_z": callback_pml_state(m_hx_z, 0),
                            "m_hz_x": callback_pml_state(m_hz_x, 2),
                            "m_hy_x": callback_pml_state(m_hy_x, 2),
                            "m_hx_y": callback_pml_state(m_hx_y, 1),
                            "m_ey_z": callback_pml_state(m_ey_z, 0),
                            "m_ez_y": callback_pml_state(m_ez_y, 1),
                            "m_ez_x": callback_pml_state(m_ez_x, 2),
                            "m_ex_z": callback_pml_state(m_ex_z, 0),
                            "m_ex_y": callback_pml_state(m_ex_y, 1),
                            "m_ey_x": callback_pml_state(m_ey_x, 2),
                        },
                        models=models,
                        gradients={},
                        fd_pad=list(fd_pad),
                        pml_width=list(pml_width),
                        is_backward=False,
                        grid_spacing=list(grid_spacing),
                    )
                )

            step_nt = min(nt - step, effective_callback_freq)
            config = make_plan_config(
                dimension=NativeDimension.EM3D,
                operation=NativeOperation.VJP,
                device=device,
                dtype=dtype,
                stencil=accuracy,
                nt=step_nt,
                n_shots=n_shots,
                spatial_shape=(nz, ny, nx),
                n_sources_per_shot=n_sources,
                n_receivers_per_shot=n_receivers,
                step_ratio=step_ratio,
                start_t=step,
                pml=(pml_z0, pml_y0, pml_x0, pml_z1, pml_y1, pml_x1),
                reciprocal_spacing=(
                    float(meta["rdz"]),
                    float(meta["rdy"]),
                    float(meta["rdx"]),
                ),
                dt=dt,
                flags=flags,
                n_threads=n_threads,
                source_component=source_component_idx,
                receiver_component=receiver_component_idx,
            )
            with NativeExecutionPlan(config) as plan:
                plan.execute_forward(
                    native_buffers,
                    storage=native_storage,
                    workspace=native_workspace,
                )
            if forward_callback is not None:
                callback_wavefields = {
                    "Ex": Ex,
                    "Ey": Ey,
                    "Ez": Ez,
                    "Hx": Hx,
                    "Hy": Hy,
                    "Hz": Hz,
                    "m_hz_y": callback_pml_state(m_hz_y, 1),
                    "m_hy_z": callback_pml_state(m_hy_z, 0),
                    "m_hx_z": callback_pml_state(m_hx_z, 0),
                    "m_hz_x": callback_pml_state(m_hz_x, 2),
                    "m_hy_x": callback_pml_state(m_hy_x, 2),
                    "m_hx_y": callback_pml_state(m_hx_y, 1),
                    "m_ey_z": callback_pml_state(m_ey_z, 0),
                    "m_ez_y": callback_pml_state(m_ez_y, 1),
                    "m_ez_x": callback_pml_state(m_ez_x, 2),
                    "m_ex_z": callback_pml_state(m_ex_z, 0),
                    "m_ex_y": callback_pml_state(m_ex_y, 1),
                    "m_ey_x": callback_pml_state(m_ey_x, 2),
                }
                forward_callback(
                    CallbackState(
                        dt=dt,
                        step=nt // step_ratio,
                        nt=nt // step_ratio,
                        wavefields=callback_wavefields,
                        models=models,
                        gradients={},
                        fd_pad=list(fd_pad),
                        pml_width=list(pml_width),
                        is_backward=False,
                        grid_spacing=list(grid_spacing),
                    )
                )
                del callback_wavefields

        ctx.save_for_backward(
            epsilon,
            sigma,
            mu,
            source_amplitude,
            ca,
            cb,
            cq,
            az,
            bz,
            az_h,
            bz_h,
            ay,
            by,
            ay_h,
            by_h,
            ax,
            bx,
            ax_h,
            bx_h,
            kz,
            kz_h,
            ky,
            ky_h,
            kx,
            kx_h,
            sources_i,
            receivers_i,
            store_ex,
            store_ey,
            store_ez,
            store_curl_x,
            store_curl_y,
            store_curl_z,
        )
        ctx.meta = {
            "dt": dt,
            "nt": nt,
            "n_shots": n_shots,
            "nz": nz,
            "ny": ny,
            "nx": nx,
            "n_sources": n_sources,
            "n_receivers": n_receivers,
            "step_ratio": step_ratio,
            "accuracy": accuracy,
            "pml_z0": pml_z0,
            "pml_y0": pml_y0,
            "pml_x0": pml_x0,
            "pml_z1": pml_z1,
            "pml_y1": pml_y1,
            "pml_x1": pml_x1,
            "source_component_idx": source_component_idx,
            "receiver_component_idx": receiver_component_idx,
            "epsilon_requires_grad": epsilon_requires_grad,
            "sigma_requires_grad": sigma_requires_grad,
            "source_requires_grad": source_requires_grad,
            "models": models,
            "fd_pad": fd_pad,
            "pml_width": pml_width,
            "backward_callback": meta["backward_callback"],
            "callback_frequency": callback_frequency,
            "n_threads": n_threads,
            "rdz": float(meta["rdz"]),
            "rdy": float(meta["rdy"]),
            "rdx": float(meta["rdx"]),
            "shot_bytes_uncomp": shot_bytes_uncomp,
            "storage_format": storage_format,
            "stream_keepalive": stream_keepalive,
            "source_coeff": float(meta["source_coeff"]),
            "model_batched": model_batched,
        }
        ctx.snapshot_allocator = snapshot_allocator

        return (
            Ex,
            Ey,
            Ez,
            Hx,
            Hy,
            Hz,
            m_hz_y,
            m_hy_z,
            m_hx_z,
            m_hz_x,
            m_hy_x,
            m_hx_y,
            m_ey_z,
            m_ez_y,
            m_ez_x,
            m_ex_z,
            m_ex_y,
            m_ey_x,
            receiver_amplitudes,
        )

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, *grad_outputs: torch.Tensor
    ) -> tuple[torch.Tensor | None, ...]:
        if torch.is_grad_enabled():
            raise RuntimeError(
                "Native maxwell3d backward does not support create_graph=True; "
                "use maxwell3d_hvp instead."
            )

        saved = ctx.saved_tensors
        epsilon, sigma, mu, source_amplitude = saved[0:4]
        ca, cb, cq = saved[4], saved[5], saved[6]
        az, bz, az_h, bz_h = saved[7], saved[8], saved[9], saved[10]
        ay, by, ay_h, by_h = saved[11], saved[12], saved[13], saved[14]
        ax, bx, ax_h, bx_h = saved[15], saved[16], saved[17], saved[18]
        kz, kz_h, ky, ky_h, kx, kx_h = (
            saved[19],
            saved[20],
            saved[21],
            saved[22],
            saved[23],
            saved[24],
        )
        sources_i, receivers_i = saved[25], saved[26]
        store_ex, store_ey, store_ez = saved[27], saved[28], saved[29]
        store_curl_x, store_curl_y, store_curl_z = (
            saved[30],
            saved[31],
            saved[32],
        )

        meta = ctx.meta
        device = ca.device
        dtype = ca.dtype

        nt = int(meta["nt"])
        n_shots = int(meta["n_shots"])
        nz = int(meta["nz"])
        ny = int(meta["ny"])
        nx = int(meta["nx"])
        n_sources = int(meta["n_sources"])
        n_receivers = int(meta["n_receivers"])
        step_ratio = int(meta["step_ratio"])
        accuracy = int(meta["accuracy"])
        pml_z0 = int(meta["pml_z0"])
        pml_y0 = int(meta["pml_y0"])
        pml_x0 = int(meta["pml_x0"])
        pml_z1 = int(meta["pml_z1"])
        pml_y1 = int(meta["pml_y1"])
        pml_x1 = int(meta["pml_x1"])
        source_component_idx = int(meta["source_component_idx"])
        receiver_component_idx = int(meta["receiver_component_idx"])
        epsilon_requires_grad = bool(meta["epsilon_requires_grad"])
        sigma_requires_grad = bool(meta["sigma_requires_grad"])
        source_requires_grad = bool(meta["source_requires_grad"])
        ca_requires_grad = epsilon_requires_grad
        cb_requires_grad = sigma_requires_grad
        backward_callback = meta["backward_callback"]
        callback_frequency = int(meta["callback_frequency"])
        models = meta["models"]
        fd_pad = meta["fd_pad"]
        pml_width = meta["pml_width"]
        n_threads = int(meta["n_threads"])
        shot_bytes_uncomp = int(meta["shot_bytes_uncomp"])
        dt = float(meta["dt"])
        storage_format = int(meta["storage_format"])
        model_batched = bool(meta.get("model_batched", False))
        ca_batched = model_batched
        cb_batched = model_batched
        cq_batched = model_batched

        grad_r = grad_outputs[-1]
        if grad_r is None or grad_r.numel() == 0:
            grad_r = torch.zeros(nt, n_shots, n_receivers, device=device, dtype=dtype)
        else:
            grad_r = grad_r.contiguous()

        lambda_ex = torch.zeros(n_shots, nz, ny, nx, device=device, dtype=dtype)
        lambda_ey = torch.zeros(n_shots, nz, ny, nx, device=device, dtype=dtype)
        lambda_ez = torch.zeros(n_shots, nz, ny, nx, device=device, dtype=dtype)
        lambda_hx = torch.zeros(n_shots, nz, ny, nx, device=device, dtype=dtype)
        lambda_hy = torch.zeros(n_shots, nz, ny, nx, device=device, dtype=dtype)
        lambda_hz = torch.zeros(n_shots, nz, ny, nx, device=device, dtype=dtype)

        if device.type == "cuda":
            compact_layout = _CompactCPMLLayout(
                n_shots,
                (nz, ny, nx),
                ((pml_z0, pml_z1), (pml_y0, pml_y1), (pml_x0, pml_x1)),
            )
            m_lambda_ey_z = compact_layout.zeros(0, device=device, dtype=dtype)
            m_lambda_ez_y = compact_layout.zeros(1, device=device, dtype=dtype)
            m_lambda_ez_x = compact_layout.zeros(2, device=device, dtype=dtype)
            m_lambda_ex_z = compact_layout.zeros(0, device=device, dtype=dtype)
            m_lambda_ex_y = compact_layout.zeros(1, device=device, dtype=dtype)
            m_lambda_ey_x = compact_layout.zeros(2, device=device, dtype=dtype)
            m_lambda_hz_y = compact_layout.zeros(1, device=device, dtype=dtype)
            m_lambda_hy_z = compact_layout.zeros(0, device=device, dtype=dtype)
            m_lambda_hx_z = compact_layout.zeros(0, device=device, dtype=dtype)
            m_lambda_hz_x = compact_layout.zeros(2, device=device, dtype=dtype)
            m_lambda_hy_x = compact_layout.zeros(2, device=device, dtype=dtype)
            m_lambda_hx_y = compact_layout.zeros(1, device=device, dtype=dtype)
            scratch_numel = 4 * sum(
                state.numel() for state in (m_lambda_ey_z, m_lambda_ez_y, m_lambda_ez_x)
            )
            adjoint_memory_scratch = torch.empty(
                scratch_numel, device=device, dtype=dtype
            )
        else:
            m_lambda_ey_z = torch.zeros_like(lambda_ex)
            m_lambda_ez_y = torch.zeros_like(lambda_ex)
            m_lambda_ez_x = torch.zeros_like(lambda_ex)
            m_lambda_ex_z = torch.zeros_like(lambda_ex)
            m_lambda_ex_y = torch.zeros_like(lambda_ex)
            m_lambda_ey_x = torch.zeros_like(lambda_ex)
            m_lambda_hz_y = torch.zeros_like(lambda_ex)
            m_lambda_hy_z = torch.zeros_like(lambda_ex)
            m_lambda_hx_z = torch.zeros_like(lambda_ex)
            m_lambda_hz_x = torch.zeros_like(lambda_ex)
            m_lambda_hy_x = torch.zeros_like(lambda_ex)
            m_lambda_hx_y = torch.zeros_like(lambda_ex)
            adjoint_memory_scratch = torch.empty(
                (6, n_shots, nz, ny, nx), device=device, dtype=dtype
            )

        if n_sources > 0:
            grad_f = torch.zeros(nt, n_shots, n_sources, device=device, dtype=dtype)
        else:
            grad_f = torch.empty(0, device=device, dtype=dtype)
        physical_shape = (n_shots, nz, ny, nx) if model_batched else (nz, ny, nx)
        grad_eps_model = (
            torch.zeros(physical_shape, device=device, dtype=dtype)
            if epsilon_requires_grad
            else torch.empty(0, device=device, dtype=dtype)
        )
        grad_sigma_model = (
            torch.zeros(physical_shape, device=device, dtype=dtype)
            if sigma_requires_grad
            else torch.empty(0, device=device, dtype=dtype)
        )
        grad_eps = grad_eps_model
        grad_sigma = grad_sigma_model
        needs_shot_reduction = (
            device.type != "cuda" and not model_batched and n_shots > 1
        )
        grad_eps_shot = (
            torch.zeros(n_shots, nz, ny, nx, device=device, dtype=dtype)
            if epsilon_requires_grad and needs_shot_reduction
            else torch.empty(0, device=device, dtype=dtype)
        )
        grad_sigma_shot = (
            torch.zeros(n_shots, nz, ny, nx, device=device, dtype=dtype)
            if sigma_requires_grad and needs_shot_reduction
            else torch.empty(0, device=device, dtype=dtype)
        )
        compute_stream_handle, stream_keepalive = _make_compute_stream(device)
        ctx.stream_keepalive = stream_keepalive
        effective_callback_freq = (
            nt if backward_callback is None else callback_frequency
        )
        if effective_callback_freq <= 0:
            effective_callback_freq = nt if nt > 0 else 1
        grad_source = (
            torch.empty_like(source_amplitude) if source_requires_grad else None
        )
        has_source_vjp = n_sources > 0 and source_amplitude.numel() > 0
        source_grad_eps = (
            torch.zeros_like(grad_eps_model)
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
                EM3DBuffer.CA: ca,
                EM3DBuffer.CB: cb,
                EM3DBuffer.CQ: cq,
                EM3DBuffer.GRAD_RECEIVER: grad_r,
                EM3DBuffer.LAMBDA_EX: lambda_ex,
                EM3DBuffer.LAMBDA_EY: lambda_ey,
                EM3DBuffer.LAMBDA_EZ: lambda_ez,
                EM3DBuffer.LAMBDA_HX: lambda_hx,
                EM3DBuffer.LAMBDA_HY: lambda_hy,
                EM3DBuffer.LAMBDA_HZ: lambda_hz,
                EM3DBuffer.MEMORY_LAMBDA_EY_Z: m_lambda_ey_z,
                EM3DBuffer.MEMORY_LAMBDA_EZ_Y: m_lambda_ez_y,
                EM3DBuffer.MEMORY_LAMBDA_EZ_X: m_lambda_ez_x,
                EM3DBuffer.MEMORY_LAMBDA_EX_Z: m_lambda_ex_z,
                EM3DBuffer.MEMORY_LAMBDA_EX_Y: m_lambda_ex_y,
                EM3DBuffer.MEMORY_LAMBDA_EY_X: m_lambda_ey_x,
                EM3DBuffer.MEMORY_LAMBDA_HZ_Y: m_lambda_hz_y,
                EM3DBuffer.MEMORY_LAMBDA_HY_Z: m_lambda_hy_z,
                EM3DBuffer.MEMORY_LAMBDA_HX_Z: m_lambda_hx_z,
                EM3DBuffer.MEMORY_LAMBDA_HZ_X: m_lambda_hz_x,
                EM3DBuffer.MEMORY_LAMBDA_HY_X: m_lambda_hy_x,
                EM3DBuffer.MEMORY_LAMBDA_HX_Y: m_lambda_hx_y,
                EM3DBuffer.GRAD_SOURCE: grad_f,
                EM3DBuffer.GRAD_CA: grad_eps_model,
                EM3DBuffer.GRAD_CB: grad_sigma_model,
                EM3DBuffer.CPML_AZ: az,
                EM3DBuffer.CPML_BZ: bz,
                EM3DBuffer.CPML_AZH: az_h,
                EM3DBuffer.CPML_BZH: bz_h,
                EM3DBuffer.CPML_AY: ay,
                EM3DBuffer.CPML_BY: by,
                EM3DBuffer.CPML_AYH: ay_h,
                EM3DBuffer.CPML_BYH: by_h,
                EM3DBuffer.CPML_AX: ax,
                EM3DBuffer.CPML_BX: bx,
                EM3DBuffer.CPML_AXH: ax_h,
                EM3DBuffer.CPML_BXH: bx_h,
                EM3DBuffer.CPML_KZ: kz,
                EM3DBuffer.CPML_KZH: kz_h,
                EM3DBuffer.CPML_KY: ky,
                EM3DBuffer.CPML_KYH: ky_h,
                EM3DBuffer.CPML_KX: kx,
                EM3DBuffer.CPML_KXH: kx_h,
                EM3DBuffer.SOURCE_INDEX: sources_i,
                EM3DBuffer.RECEIVER_INDEX: receivers_i,
            }
        )
        native_storage = make_native_storage(
            {
                EM3DStorageRole.EX: store_ex,
                EM3DStorageRole.EY: store_ey,
                EM3DStorageRole.EZ: store_ez,
                EM3DStorageRole.CURL_X: store_curl_x,
                EM3DStorageRole.CURL_Y: store_curl_y,
                EM3DStorageRole.CURL_Z: store_curl_z,
            },
            storage_format=storage_format,
            shot_bytes=shot_bytes_uncomp,
        )
        native_workspace = make_native_workspace(
            {
                EM3DWorkspaceRole.ADJOINT_MEMORY: adjoint_memory_scratch,
                EM3DWorkspaceRole.GRAD_CA_PER_SHOT: grad_eps_shot,
                EM3DWorkspaceRole.GRAD_CB_PER_SHOT: grad_sigma_shot,
            },
            stream=compute_stream_handle,
        )

        for chunk_idx, step in enumerate(range(nt, 0, -effective_callback_freq)):
            step_nt = min(step, effective_callback_freq)
            chunk_flags = flags
            if chunk_idx == 0:
                chunk_flags |= NativePlanFlag.ZERO_GRAD_ON_ENTRY
            config = make_plan_config(
                dimension=NativeDimension.EM3D,
                operation=NativeOperation.VJP,
                device=device,
                dtype=dtype,
                stencil=accuracy,
                nt=step_nt,
                n_shots=n_shots,
                spatial_shape=(nz, ny, nx),
                n_sources_per_shot=n_sources,
                n_receivers_per_shot=n_receivers,
                step_ratio=step_ratio,
                start_t=step,
                pml=(pml_z0, pml_y0, pml_x0, pml_z1, pml_y1, pml_x1),
                reciprocal_spacing=(
                    float(meta["rdz"]),
                    float(meta["rdy"]),
                    float(meta["rdx"]),
                ),
                dt=dt,
                flags=chunk_flags,
                n_threads=n_threads,
                source_component=source_component_idx,
                receiver_component=receiver_component_idx,
            )
            with NativeExecutionPlan(config) as plan:
                plan.execute_vjp(native_buffers, native_storage, native_workspace)
            if has_source_vjp:
                first_t = step - step_nt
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
                    dimension=NativeDimension.EM3D,
                    stencil=accuracy,
                    source=source_chunk,
                    cb=cb,
                    source_index=sources_i,
                    grad_source_term=grad_f_chunk,
                    grad_source=grad_source_chunk,
                    grad_epsilon=source_grad_eps,
                    grad_sigma=source_grad_sigma,
                    source_scale=float(meta["source_coeff"]),
                    dt=dt,
                    nt=step_nt,
                    n_shots=n_shots,
                    n_sources_per_shot=n_sources,
                    model_numel=nz * ny * nx,
                    cb_batched=cb_batched,
                    epsilon_requires_grad=epsilon_requires_grad,
                    sigma_requires_grad=sigma_requires_grad,
                    stream=compute_stream_handle,
                )
            grad_eps = (
                grad_eps_model + source_grad_eps
                if source_grad_eps is not None
                else grad_eps_model
            )
            grad_sigma = (
                grad_sigma_model + source_grad_sigma
                if source_grad_sigma is not None
                else grad_sigma_model
            )

            if backward_callback is not None:
                callback_gradients = {}
                if epsilon_requires_grad:
                    callback_gradients["epsilon"] = grad_eps
                if sigma_requires_grad:
                    callback_gradients["sigma"] = grad_sigma
                backward_callback(
                    CallbackState(
                        dt=dt,
                        step=step - 1,
                        nt=nt,
                        wavefields={
                            "lambda_Ex": lambda_ex,
                            "lambda_Ey": lambda_ey,
                            "lambda_Ez": lambda_ez,
                            "lambda_Hx": lambda_hx,
                            "lambda_Hy": lambda_hy,
                            "lambda_Hz": lambda_hz,
                        },
                        models=models,
                        gradients=callback_gradients,
                        fd_pad=list(fd_pad),
                        pml_width=list(pml_width),
                        is_backward=True,
                    )
                )

        grad_eps_out = (
            (grad_eps if model_batched else grad_eps.unsqueeze(0))
            if epsilon_requires_grad
            else None
        )
        grad_sigma_out = (
            (grad_sigma if model_batched else grad_sigma.unsqueeze(0))
            if sigma_requires_grad
            else None
        )
        return (
            grad_eps_out,
            grad_sigma_out,
            None,
            grad_source,
            None,
            None,
            None,
            None,
        )


__all__ = ["Maxwell3DForwardFunc"]
