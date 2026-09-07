import warnings
from collections.abc import Sequence
from typing import Any

import torch

from .. import staggered
from ..callbacks import Callback, CallbackState
from ..dispersion import DebyeDispersion
from ..grid_utils import _normalize_grid_spacing_2d, _normalize_pml_width_2d
from ..native_execution import (
    NativeDimension,
    NativeExecutionPlan,
    NativeOperation,
    NativePlanFlag,
    TM2DBuffer,
    make_native_buffer_set,
    make_native_workspace,
    make_plan_config,
    native_prepare_material,
    native_prepare_source,
)
from ..padding import create_or_pad, zero_interior
from ..storage import _resolve_storage_compression
from ..utils import C0, EP0, compile_material_coefficients
from .common import (
    _init_polarization_state,
    _make_compute_stream,
    _pad_dispersion_for_model,
)
from .tm2d_autograd import MaxwellTMForwardFunc
from .tm2d_helpers import (
    _init_tm_wavefield,
    _physical_tm2d_callback_wavefields,
    _unscale_tm2d_outputs,
)
from .tm2d_python import maxwell_python


def maxwell_c_cuda(
    epsilon: torch.Tensor,
    sigma: torch.Tensor,
    mu: torch.Tensor,
    grid_spacing: float | Sequence[float],
    dt: float,
    source_amplitude: torch.Tensor | None,
    source_location: torch.Tensor | None,
    receiver_location: torch.Tensor | None,
    stencil: int,
    pml_width: int | Sequence[int],
    max_vel: float | None,
    Ey_0: torch.Tensor | None,
    Hx_0: torch.Tensor | None,
    Hz_0: torch.Tensor | None,
    m_Ey_x_0: torch.Tensor | None,
    m_Ey_z_0: torch.Tensor | None,
    m_Hx_z_0: torch.Tensor | None,
    m_Hz_x_0: torch.Tensor | None,
    nt: int | None,
    model_gradient_sampling_interval: int,
    freq_taper_frac: float,
    time_pad_frac: float,
    time_taper: bool,
    save_snapshots: bool | None,
    forward_callback: Callback | None,
    backward_callback: Callback | None,
    callback_frequency: int,
    storage_mode: str = "device",
    storage_compression: bool | str = False,
    storage_bytes_limit_device: int | None = None,
    n_threads: int | None = None,
    dispersion: DebyeDispersion | None = None,
    fallback: str = "reference",
):
    """Performs Maxwell propagation using the native C/CUDA backend."""

    if epsilon.ndim not in {2, 3}:
        raise RuntimeError("epsilon must be 2D or batched 3D")
    if sigma.shape != epsilon.shape:
        raise RuntimeError("sigma must have same shape as epsilon")
    if mu.shape != epsilon.shape:
        raise RuntimeError("mu must have same shape as epsilon")

    device = epsilon.device
    dtype = epsilon.dtype
    original_dtype = dtype
    original_device = device
    model_batched = epsilon.ndim == 3
    model_ny, model_nx = epsilon.shape[-2:]

    backend_device = device
    if device.type not in {"cpu", "cuda"}:
        raise NotImplementedError("C/CUDA backend supports only cpu and cuda devices.")
    grid_spacing = _normalize_grid_spacing_2d(grid_spacing)
    dy, dx = grid_spacing

    n_threads_val = 0
    if n_threads is not None:
        n_threads_val = int(n_threads)
        if n_threads_val < 0:
            raise ValueError("n_threads must be >= 0 when provided.")

    pml_width_list = _normalize_pml_width_2d(pml_width)

    if nt is None:
        if source_amplitude is None:
            raise ValueError("Either nt or source_amplitude must be provided")
        nt = source_amplitude.shape[-1]
    nt_steps = int(nt)

    gradient_sampling_interval = int(model_gradient_sampling_interval)
    if gradient_sampling_interval < 1:
        gradient_sampling_interval = 1
    if nt_steps > 0:
        gradient_sampling_interval = min(gradient_sampling_interval, nt_steps)

    if source_amplitude is not None and source_amplitude.numel() > 0:
        n_shots = source_amplitude.shape[0]
    elif source_location is not None and source_location.numel() > 0:
        n_shots = source_location.shape[0]
    elif receiver_location is not None and receiver_location.numel() > 0:
        n_shots = receiver_location.shape[0]
    else:
        n_shots = 1

    if model_batched and int(epsilon.shape[0]) != n_shots:
        raise RuntimeError(
            "Batched model count must match the effective shot count after normalization."
        )

    if max_vel is None:
        max_vel = float((1.0 / torch.sqrt(epsilon * mu)).max().item()) * C0
    model_requires_grad = epsilon.requires_grad or sigma.requires_grad
    source_requires_grad = bool(
        source_amplitude is not None and source_amplitude.requires_grad
    )
    autograd_required = model_requires_grad or source_requires_grad

    scale_ctx: dict[str, Any] | None = None
    pml_dt = dt
    pml_grid_spacing = grid_spacing
    pml_max_vel = max_vel
    pml_freq = 0.5 / pml_dt

    fd_pad = stencil // 2
    fd_pad_list = [fd_pad, fd_pad - 1, fd_pad, fd_pad - 1]
    total_pad = [fd + pml for fd, pml in zip(fd_pad_list, pml_width_list)]

    padded_ny = model_ny + total_pad[0] + total_pad[1]
    padded_nx = model_nx + total_pad[2] + total_pad[3]
    padded_size = (
        (int(epsilon.shape[0]), padded_ny, padded_nx)
        if model_batched
        else (padded_ny, padded_nx)
    )

    epsilon_padded = create_or_pad(
        epsilon, total_pad, device, dtype, padded_size, mode="replicate"
    )
    sigma_padded = create_or_pad(
        sigma, total_pad, device, dtype, padded_size, mode="replicate"
    )
    mu_padded = create_or_pad(
        mu, total_pad, device, dtype, padded_size, mode="replicate"
    )

    dispersion_padded = _pad_dispersion_for_model(
        dispersion,
        model_shape=tuple(epsilon.shape[-2:]),
        total_pad=total_pad,
        padded_size=(padded_ny, padded_nx),
        device=device,
        dtype=dtype,
    )
    if dispersion_padded is not None:
        material = compile_material_coefficients(
            epsilon_padded,
            sigma_padded,
            mu_padded,
            dt,
            dispersion=dispersion_padded,
        )
        ca = (
            material["ca"].contiguous()
            if model_batched
            else material["ca"][None, :, :].contiguous()
        )
        cb = (
            material["cb"].contiguous()
            if model_batched
            else material["cb"][None, :, :].contiguous()
        )
        cq = (
            material["cq"].contiguous()
            if model_batched
            else material["cq"][None, :, :].contiguous()
        )
        compute_stream_handle, material_stream_keepalive = _make_compute_stream(
            backend_device
        )
        has_dispersion = True
        debye = material["debye"]
    elif autograd_required:
        ca = torch.empty(0, device=device, dtype=dtype)
        cb = torch.empty(0, device=device, dtype=dtype)
        cq = torch.empty(0, device=device, dtype=dtype)
        has_dispersion = False
        debye = None
    else:
        epsilon_native = (
            epsilon_padded if model_batched else epsilon_padded.unsqueeze(0)
        ).contiguous()
        sigma_native = (
            sigma_padded if model_batched else sigma_padded.unsqueeze(0)
        ).contiguous()
        mu_native = (
            mu_padded if model_batched else mu_padded.unsqueeze(0)
        ).contiguous()
        ca = torch.empty_like(epsilon_native)
        cb = torch.empty_like(epsilon_native)
        cq = torch.empty_like(epsilon_native)
        compute_stream_handle, material_stream_keepalive = _make_compute_stream(
            backend_device
        )
        native_prepare_material(
            dimension=NativeDimension.TM2D,
            stencil=stencil,
            epsilon=epsilon_native,
            sigma=sigma_native,
            mu=mu_native,
            ca=ca,
            cb=cb,
            cq=cq,
            dt=dt,
            stream=compute_stream_handle,
        )
        has_dispersion = False
        debye = None

    flat_model_shape = padded_ny * padded_nx
    if source_location is not None and source_location.numel() > 0:
        source_y = source_location[..., 0] + total_pad[0]
        source_x = source_location[..., 1] + total_pad[2]
        sources_i = (source_y * padded_nx + source_x).long().contiguous()
        n_sources = source_location.shape[1]
    else:
        sources_i = torch.empty(0, device=device, dtype=torch.long)
        n_sources = 0

    if receiver_location is not None and receiver_location.numel() > 0:
        receiver_y = receiver_location[..., 0] + total_pad[0]
        receiver_x = receiver_location[..., 1] + total_pad[2]
        receivers_i = (receiver_y * padded_nx + receiver_x).long().contiguous()
        n_receivers = receiver_location.shape[1]
    else:
        receivers_i = torch.empty(0, device=device, dtype=torch.long)
        n_receivers = 0

    source_coeff = -1.0 / (dx * dy)
    if n_sources > 0 and source_amplitude is not None and source_amplitude.numel() > 0:
        source_values = source_amplitude.permute(2, 0, 1).contiguous().reshape(-1)
        if autograd_required:
            source_injection = torch.empty(0, device=device, dtype=dtype)
        else:
            source_injection = torch.empty_like(source_values)
            native_prepare_source(
                dimension=NativeDimension.TM2D,
                stencil=stencil,
                source=source_values,
                cb=cb,
                source_index=sources_i,
                source_term=source_injection,
                source_scale=source_coeff,
                nt=nt_steps,
                n_shots=n_shots,
                n_sources_per_shot=n_sources,
                model_numel=flat_model_shape,
                cb_batched=model_batched,
                stream=compute_stream_handle,
            )
    else:
        source_values = torch.empty(0, device=device, dtype=dtype)
        source_injection = torch.empty(0, device=device, dtype=dtype)
    size_with_batch = (n_shots, padded_ny, padded_nx)
    field_dtype = dtype
    state_shot_scale = None
    state_h_scale = None
    state_e_memory_scale = None
    state_h_memory_scale = None
    Ey = _init_tm_wavefield(
        Ey_0,
        n_shots=n_shots,
        size_with_batch=size_with_batch,
        fd_pad_list=fd_pad_list,
        device=device,
        dtype=field_dtype,
        contiguous=True,
        value_scale=state_shot_scale,
    )
    Hx = _init_tm_wavefield(
        Hx_0,
        n_shots=n_shots,
        size_with_batch=size_with_batch,
        fd_pad_list=fd_pad_list,
        device=device,
        dtype=field_dtype,
        contiguous=True,
        value_scale=state_h_scale,
    )
    Hz = _init_tm_wavefield(
        Hz_0,
        n_shots=n_shots,
        size_with_batch=size_with_batch,
        fd_pad_list=fd_pad_list,
        device=device,
        dtype=field_dtype,
        contiguous=True,
        value_scale=state_h_scale,
    )
    m_Ey_x = _init_tm_wavefield(
        m_Ey_x_0,
        n_shots=n_shots,
        size_with_batch=size_with_batch,
        fd_pad_list=fd_pad_list,
        device=device,
        dtype=dtype,
        contiguous=True,
        value_scale=state_e_memory_scale,
    )
    m_Ey_z = _init_tm_wavefield(
        m_Ey_z_0,
        n_shots=n_shots,
        size_with_batch=size_with_batch,
        fd_pad_list=fd_pad_list,
        device=device,
        dtype=dtype,
        contiguous=True,
        value_scale=state_e_memory_scale,
    )
    m_Hx_z = _init_tm_wavefield(
        m_Hx_z_0,
        n_shots=n_shots,
        size_with_batch=size_with_batch,
        fd_pad_list=fd_pad_list,
        device=device,
        dtype=dtype,
        contiguous=True,
        value_scale=state_h_memory_scale,
    )
    m_Hz_x = _init_tm_wavefield(
        m_Hz_x_0,
        n_shots=n_shots,
        size_with_batch=size_with_batch,
        fd_pad_list=fd_pad_list,
        device=device,
        dtype=dtype,
        contiguous=True,
        value_scale=state_h_memory_scale,
    )

    for wf, dim in zip([m_Ey_x, m_Ey_z, m_Hx_z, m_Hz_x], [1, 0, 0, 1]):
        zero_interior(wf, fd_pad_list, pml_width_list, dim)

    (
        ay,
        ay_h,
        ax,
        ax_h,
        by,
        by_h,
        bx,
        bx_h,
        ky,
        ky_h,
        kx,
        kx_h,
    ) = staggered.set_pml_profiles(
        pml_width=pml_width_list,
        accuracy=stencil,
        fd_pad=fd_pad_list,
        dt=pml_dt,
        grid_spacing=pml_grid_spacing,
        max_vel=pml_max_vel,
        dtype=dtype,
        device=device,
        pml_freq=pml_freq,
        ny=padded_ny,
        nx=padded_nx,
        eps_scale=EP0,
    )

    ay_flat = ay.squeeze().contiguous()
    ay_h_flat = ay_h.squeeze().contiguous()
    ax_flat = ax.squeeze().contiguous()
    ax_h_flat = ax_h.squeeze().contiguous()
    by_flat = by.squeeze().contiguous()
    by_h_flat = by_h.squeeze().contiguous()
    bx_flat = bx.squeeze().contiguous()
    bx_h_flat = bx_h.squeeze().contiguous()
    ky_flat = ky.squeeze().contiguous()
    ky_h_flat = ky_h.squeeze().contiguous()
    kx_flat = kx.squeeze().contiguous()
    kx_h_flat = kx_h.squeeze().contiguous()
    f = source_injection.contiguous()

    pml_y0 = fd_pad_list[0] + pml_width_list[0]
    pml_y1 = padded_ny - fd_pad_list[1] - pml_width_list[1]
    pml_x0 = fd_pad_list[2] + pml_width_list[2]
    pml_x1 = padded_nx - fd_pad_list[3] - pml_width_list[3]

    if has_dispersion and (autograd_required or (save_snapshots is True)):
        if fallback == "error":
            raise NotImplementedError(
                "Debye native backend supports forward inference only; "
                "gradients or snapshot storage with dispersion require the "
                "Python reference backend (fallback='reference')."
            )
        warnings.warn(
            "Debye native backend currently supports forward inference only; "
            "falling back to the Python backend for gradients or snapshot storage.",
            RuntimeWarning,
        )
        return maxwell_python(
            epsilon,
            sigma,
            mu,
            grid_spacing,
            dt,
            source_amplitude,
            source_location,
            receiver_location,
            stencil,
            pml_width,
            max_vel,
            Ey_0,
            Hx_0,
            Hz_0,
            m_Ey_x_0,
            m_Ey_z_0,
            m_Hx_z_0,
            m_Hz_x_0,
            nt,
            model_gradient_sampling_interval,
            freq_taper_frac,
            time_pad_frac,
            time_taper,
            save_snapshots,
            forward_callback,
            backward_callback,
            callback_frequency,
            storage_mode,
            storage_compression,
            storage_bytes_limit_device,
            n_threads,
            dispersion,
            validate_material_inputs=False,
        )

    if torch._C._are_functorch_transforms_active():
        raise NotImplementedError(
            "torch.func transforms are not supported for the C/CUDA backend."
        )

    _, _, storage_bytes_per_elem, storage_format = _resolve_storage_compression(
        storage_compression,
        dtype,
        device,
        context="storage_compression",
    )

    do_save_snapshots = (
        model_requires_grad if save_snapshots is None else save_snapshots
    )
    if model_requires_grad and save_snapshots is False:
        warnings.warn(
            "save_snapshots=False but model parameters require gradients. "
            "Backward pass will fail.",
            UserWarning,
        )

    storage_mode_str = storage_mode.lower()
    if storage_mode_str not in {"device", "none", "auto"}:
        raise ValueError(
            "storage_mode must be 'device', 'none', or 'auto', "
            f"but got {storage_mode!r}"
        )

    needs_storage = do_save_snapshots and model_requires_grad
    effective_storage_mode_str = storage_mode_str
    if not needs_storage:
        if effective_storage_mode_str == "auto":
            effective_storage_mode_str = "none"
    else:
        if effective_storage_mode_str == "none":
            raise ValueError(
                "storage_mode='none' is not compatible with gradient computation "
                "when model parameters require gradients."
            )
        if effective_storage_mode_str == "auto":
            num_elements_per_shot = padded_ny * padded_nx
            shot_bytes_uncomp = num_elements_per_shot * storage_bytes_per_elem
            n_stored = (
                nt_steps + gradient_sampling_interval - 1
            ) // gradient_sampling_interval
            total_bytes = n_stored * n_shots * shot_bytes_uncomp * 2
            if (
                storage_bytes_limit_device is not None
                and total_bytes > storage_bytes_limit_device
            ):
                raise MemoryError(
                    "Device snapshot storage requires "
                    f"{total_bytes} bytes, exceeding storage_bytes_limit_device="
                    f"{storage_bytes_limit_device}."
                )
            effective_storage_mode_str = "device"

    callback_models = {
        "epsilon": epsilon_padded,
        "sigma": sigma_padded,
        "mu": mu_padded,
    }
    if dispersion is not None:
        callback_models["dispersion"] = dispersion

    use_custom_autograd = autograd_required and (
        not model_requires_grad or do_save_snapshots
    )
    if use_custom_autograd:
        epsilon_native = (
            epsilon_padded if model_batched else epsilon_padded.unsqueeze(0)
        ).contiguous()
        sigma_native = (
            sigma_padded if model_batched else sigma_padded.unsqueeze(0)
        ).contiguous()
        mu_native = (
            mu_padded if model_batched else mu_padded.unsqueeze(0)
        ).contiguous()
        result = MaxwellTMForwardFunc.apply(
            epsilon_native,
            sigma_native,
            mu_native,
            source_values,
            ay_flat,
            by_flat,
            ay_h_flat,
            by_h_flat,
            ax_flat,
            bx_flat,
            ax_h_flat,
            bx_h_flat,
            ky_flat,
            ky_h_flat,
            kx_flat,
            kx_h_flat,
            sources_i,
            receivers_i,
            1.0 / dy,
            1.0 / dx,
            dt,
            nt_steps,
            n_shots,
            padded_ny,
            padded_nx,
            n_sources,
            n_receivers,
            gradient_sampling_interval,
            stencil,
            model_batched,
            model_batched,
            model_batched,
            pml_y0,
            pml_x0,
            pml_y1,
            pml_x1,
            tuple(fd_pad_list),
            tuple(pml_width_list),
            callback_models,
            forward_callback,
            backward_callback,
            callback_frequency,
            scale_ctx,
            effective_storage_mode_str,
            storage_format,
            storage_compression,
            Ey,
            Hx,
            Hz,
            m_Ey_x,
            m_Ey_z,
            m_Hx_z,
            m_Hz_x,
            n_threads_val,
            backend_device,
        )
        if len(result) == 9:
            (
                Ey_out,
                Hx_out,
                Hz_out,
                m_Ey_x_out,
                m_Ey_z_out,
                m_Hx_z_out,
                m_Hz_x_out,
                receiver_amplitudes,
                _ctx_handle,
            ) = result
        else:
            (
                Ey_out,
                Hx_out,
                Hz_out,
                m_Ey_x_out,
                m_Ey_z_out,
                m_Hx_z_out,
                m_Hz_x_out,
                receiver_amplitudes,
            ) = result

        (
            Ey_out,
            Hx_out,
            Hz_out,
            m_Ey_x_out,
            m_Ey_z_out,
            m_Hx_z_out,
            m_Hz_x_out,
            receiver_amplitudes,
        ) = _unscale_tm2d_outputs(
            scale_ctx=scale_ctx,
            Ey=Ey_out,
            Hx=Hx_out,
            Hz=Hz_out,
            m_Ey_x=m_Ey_x_out,
            m_Ey_z=m_Ey_z_out,
            m_Hx_z=m_Hx_z_out,
            m_Hz_x=m_Hz_x_out,
            receiver_amplitudes=receiver_amplitudes,
        )

        s = (
            slice(None),
            slice(
                fd_pad_list[0],
                padded_ny - fd_pad_list[1] if fd_pad_list[1] > 0 else None,
            ),
            slice(
                fd_pad_list[2],
                padded_nx - fd_pad_list[3] if fd_pad_list[3] > 0 else None,
            ),
        )
        result = (
            Ey_out[s],
            Hx_out[s],
            Hz_out[s],
            m_Ey_x_out[s],
            m_Ey_z_out[s],
            m_Hx_z_out[s],
            m_Hz_x_out[s],
            receiver_amplitudes,
        )
        if original_device != device or original_dtype != dtype:
            result = tuple(
                t.to(device=original_device, dtype=original_dtype)
                if t.is_floating_point()
                else t.to(device=original_device)
                for t in result
            )
        return result

    if n_receivers > 0:
        receiver_amplitudes = torch.zeros(
            nt_steps,
            n_shots,
            n_receivers,
            device=device,
            dtype=dtype,
        )
    else:
        receiver_amplitudes = torch.empty(0, device=device, dtype=dtype)

    polarization = torch.empty(0, device=device, dtype=dtype)
    ey_prev = torch.empty(0, device=device, dtype=dtype)
    debye_a = torch.empty(0, device=device, dtype=dtype)
    debye_b = torch.empty(0, device=device, dtype=dtype)
    debye_cp = torch.empty(0, device=device, dtype=dtype)
    n_poles = 0
    if has_dispersion and debye is not None:
        n_poles = int(debye["n_poles"])
        polarization = _init_polarization_state(
            n_shots=n_shots,
            n_poles=n_poles,
            spatial_shape=(padded_ny, padded_nx),
            device=device,
            dtype=dtype,
        ).contiguous()
        ey_prev = torch.empty_like(Ey, dtype=dtype)
        debye_a = debye["a"].contiguous()
        debye_b = debye["b"].contiguous()
        debye_cp = debye["cp"].contiguous()

    effective_callback_freq = (
        nt_steps if forward_callback is None else callback_frequency
    )
    compute_stream_handle, _keepalive = _make_compute_stream(device)
    flags = NativePlanFlag(0)
    if model_batched:
        flags |= (
            NativePlanFlag.CA_BATCHED
            | NativePlanFlag.CB_BATCHED
            | NativePlanFlag.CQ_BATCHED
        )
    if has_dispersion:
        flags |= NativePlanFlag.HAS_DISPERSION
    native_buffers = make_native_buffer_set(
        {
            TM2DBuffer.CA: ca,
            TM2DBuffer.CB: cb,
            TM2DBuffer.CQ: cq,
            TM2DBuffer.SOURCE: f,
            TM2DBuffer.EY: Ey,
            TM2DBuffer.HX: Hx,
            TM2DBuffer.HZ: Hz,
            TM2DBuffer.MEMORY_EY_X: m_Ey_x,
            TM2DBuffer.MEMORY_EY_Z: m_Ey_z,
            TM2DBuffer.MEMORY_HX_Z: m_Hx_z,
            TM2DBuffer.MEMORY_HZ_X: m_Hz_x,
            TM2DBuffer.DEBYE_A: debye_a,
            TM2DBuffer.DEBYE_B: debye_b,
            TM2DBuffer.DEBYE_CP: debye_cp,
            TM2DBuffer.POLARIZATION: polarization,
            TM2DBuffer.EY_PREVIOUS: ey_prev,
            TM2DBuffer.RECEIVER: receiver_amplitudes,
            TM2DBuffer.CPML_AY: ay_flat,
            TM2DBuffer.CPML_BY: by_flat,
            TM2DBuffer.CPML_AYH: ay_h_flat,
            TM2DBuffer.CPML_BYH: by_h_flat,
            TM2DBuffer.CPML_AX: ax_flat,
            TM2DBuffer.CPML_BX: bx_flat,
            TM2DBuffer.CPML_AXH: ax_h_flat,
            TM2DBuffer.CPML_BXH: bx_h_flat,
            TM2DBuffer.CPML_KY: ky_flat,
            TM2DBuffer.CPML_KYH: ky_h_flat,
            TM2DBuffer.CPML_KX: kx_flat,
            TM2DBuffer.CPML_KXH: kx_h_flat,
            TM2DBuffer.SOURCE_INDEX: sources_i,
            TM2DBuffer.RECEIVER_INDEX: receivers_i,
        }
    )
    native_workspace = make_native_workspace({}, stream=compute_stream_handle)

    for step in range(0, nt_steps, effective_callback_freq):
        step_nt = min(nt_steps - step, effective_callback_freq)
        config = make_plan_config(
            dimension=NativeDimension.TM2D,
            operation=NativeOperation.FORWARD,
            device=backend_device,
            dtype=dtype,
            stencil=stencil,
            nt=step_nt,
            n_shots=n_shots,
            spatial_shape=(padded_ny, padded_nx),
            n_sources_per_shot=n_sources,
            n_receivers_per_shot=n_receivers,
            step_ratio=gradient_sampling_interval,
            start_t=step,
            pml=(pml_y0, pml_x0, pml_y1, pml_x1),
            reciprocal_spacing=(1.0 / dy, 1.0 / dx),
            dt=dt,
            flags=flags,
            n_poles=n_poles,
            n_threads=n_threads_val,
        )
        with NativeExecutionPlan(config) as plan:
            plan.execute_forward(native_buffers, workspace=native_workspace)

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
            if has_dispersion:
                callback_wavefields["polarization"] = polarization.sum(dim=1)
            forward_callback(
                CallbackState(
                    dt=dt,
                    step=step + step_nt,
                    nt=nt_steps,
                    wavefields=callback_wavefields,
                    models=callback_models,
                    gradients=None,
                    fd_pad=fd_pad_list,
                    pml_width=pml_width_list,
                    is_backward=False,
                    grid_spacing=[dy, dx],
                )
            )

    (
        Ey,
        Hx,
        Hz,
        m_Ey_x,
        m_Ey_z,
        m_Hx_z,
        m_Hz_x,
        receiver_amplitudes,
    ) = _unscale_tm2d_outputs(
        scale_ctx=scale_ctx,
        Ey=Ey,
        Hx=Hx,
        Hz=Hz,
        m_Ey_x=m_Ey_x,
        m_Ey_z=m_Ey_z,
        m_Hx_z=m_Hx_z,
        m_Hz_x=m_Hz_x,
        receiver_amplitudes=receiver_amplitudes,
        inplace_float_outputs=True,
    )

    s = (
        slice(None),
        slice(
            fd_pad_list[0], padded_ny - fd_pad_list[1] if fd_pad_list[1] > 0 else None
        ),
        slice(
            fd_pad_list[2], padded_nx - fd_pad_list[3] if fd_pad_list[3] > 0 else None
        ),
    )
    result = (
        Ey[s],
        Hx[s],
        Hz[s],
        m_Ey_x[s],
        m_Ey_z[s],
        m_Hx_z[s],
        m_Hz_x[s],
        receiver_amplitudes,
    )
    if original_device != device or original_dtype != dtype:
        result = tuple(
            t.to(device=original_device, dtype=original_dtype)
            if t.is_floating_point()
            else t.to(device=original_device)
            for t in result
        )
    return result


__all__ = ["maxwell_c_cuda"]
