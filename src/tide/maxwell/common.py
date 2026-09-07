from collections.abc import Callable
from typing import Any

import torch

from ..dispersion import DebyeDispersion
from ..callbacks import Callback, CallbackState
from ..native_execution import NativeDimension, native_prepare_born_material
from ..padding import create_or_pad
from ..storage import STORAGE_NONE
from ..utils import EP0

_CTX_HANDLE_REGISTRY: dict[int, dict[str, Any]] = {}
_CTX_HANDLE_COUNTER = iter(range(1 << 62))

ReceiverMisfit = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]

def _validate_tensor_compatibility(
    reference: torch.Tensor,
    tensor: torch.Tensor | None,
    name: str,
    *,
    match_shape: bool = False,
    match_dtype: bool = True,
) -> None:
    if tensor is None:
        return
    if tensor.device != reference.device:
        raise ValueError(f"{name} must be on the same device as epsilon.")
    if match_dtype and tensor.dtype != reference.dtype:
        raise ValueError(f"{name} must have the same dtype as epsilon.")
    if match_shape and tensor.shape != reference.shape:
        raise ValueError(f"{name} must have the same shape as epsilon.")



def _register_ctx_handle(ctx_data: dict[str, Any]) -> torch.Tensor:
    handle = next(_CTX_HANDLE_COUNTER)
    _CTX_HANDLE_REGISTRY[handle] = ctx_data
    return torch.tensor(handle, dtype=torch.int64)


def _get_ctx_handle(handle: int) -> dict[str, Any]:
    try:
        return _CTX_HANDLE_REGISTRY[handle]
    except KeyError as exc:
        raise RuntimeError(f"Unknown context handle: {handle}") from exc


def _release_ctx_handle(handle: int | None) -> None:
    if handle is None:
        return
    _CTX_HANDLE_REGISTRY.pop(handle, None)


def _stream_handle(stream: Any | None) -> int:
    if stream is None:
        return 0
    return int(getattr(stream, "cuda_stream", 0) or 0)


def _make_storage_streams(
    device: torch.device, storage_mode: int
) -> tuple[int, int, tuple[Any, ...]]:
    if device.type != "cuda":
        return 0, 0, ()

    compute_stream = torch.cuda.current_stream(device=device)
    return _stream_handle(compute_stream), 0, (compute_stream,)


def _make_compute_stream(
    device: torch.device,
) -> tuple[int, tuple[Any, ...]]:
    compute_stream_handle, _, keepalive = _make_storage_streams(device, STORAGE_NONE)
    return compute_stream_handle, keepalive


class _NativeBornMaterialFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        epsilon: torch.Tensor,
        sigma: torch.Tensor,
        mu: torch.Tensor,
        depsilon: torch.Tensor,
        dsigma: torch.Tensor,
        dt: float,
        dimension: NativeDimension,
    ) -> tuple[torch.Tensor, ...]:
        for name, tensor in (
            ("sigma", sigma),
            ("mu", mu),
            ("depsilon", depsilon),
            ("dsigma", dsigma),
        ):
            _validate_tensor_compatibility(
                epsilon,
                tensor,
                name,
                match_shape=True,
            )
        ca = torch.empty_like(epsilon)
        cb = torch.empty_like(epsilon)
        cq = torch.empty_like(epsilon)
        dca = torch.empty_like(epsilon)
        dcb = torch.empty_like(epsilon)
        stream_handle, stream_keepalive = _make_compute_stream(epsilon.device)
        native_prepare_born_material(
            dimension=dimension,
            stencil=2,
            epsilon=epsilon,
            sigma=sigma,
            mu=mu,
            depsilon=depsilon,
            dsigma=dsigma,
            ca=ca,
            cb=cb,
            cq=cq,
            dca=dca,
            dcb=dcb,
            dt=dt,
            stream=stream_handle,
        )
        ctx.save_for_backward(epsilon, sigma, depsilon, dsigma, ca, cb)
        ctx.dt = dt
        ctx.stream_keepalive = stream_keepalive
        return ca, cb, cq, dca, dcb

    @staticmethod
    def backward(
        ctx: Any,
        grad_ca: torch.Tensor | None,
        grad_cb: torch.Tensor | None,
        grad_cq: torch.Tensor | None,
        grad_dca: torch.Tensor | None,
        grad_dcb: torch.Tensor | None,
    ) -> tuple[Any, ...]:
        epsilon, sigma, depsilon, dsigma, ca, cb = ctx.saved_tensors
        del grad_cq
        zero = torch.zeros((), device=cb.device, dtype=cb.dtype)
        grad_ca = zero if grad_ca is None else grad_ca
        grad_cb = zero if grad_cb is None else grad_cb
        grad_dca = zero if grad_dca is None else grad_dca
        grad_dcb = zero if grad_dcb is None else grad_dcb

        dt = ctx.dt
        cb_sq = cb * cb
        cb_cu = cb_sq * cb
        dca_depsilon = EP0 * (1.0 - ca) * cb / dt
        dcb_depsilon = -EP0 * cb_sq / dt
        dca_dsigma = -0.5 * (1.0 + ca) * cb
        dcb_dsigma = -0.5 * cb_sq

        d2ca_depsilon2 = -2.0 * EP0 * EP0 * sigma * cb_cu / (dt * dt)
        d2ca_depsilon_dsigma = EP0 * ca * cb_sq / dt
        d2ca_dsigma2 = EP0 * epsilon * cb_cu / dt
        d2cb_depsilon2 = 2.0 * EP0 * EP0 * cb_cu / (dt * dt)
        d2cb_depsilon_dsigma = EP0 * cb_cu / dt
        d2cb_dsigma2 = 0.5 * cb_cu

        grad_epsilon = (
            grad_ca * dca_depsilon
            + grad_cb * dcb_depsilon
            + grad_dca * (d2ca_depsilon2 * depsilon + d2ca_depsilon_dsigma * dsigma)
            + grad_dcb * (d2cb_depsilon2 * depsilon + d2cb_depsilon_dsigma * dsigma)
        )
        grad_sigma = (
            grad_ca * dca_dsigma
            + grad_cb * dcb_dsigma
            + grad_dca * (d2ca_depsilon_dsigma * depsilon + d2ca_dsigma2 * dsigma)
            + grad_dcb * (d2cb_depsilon_dsigma * depsilon + d2cb_dsigma2 * dsigma)
        )
        grad_depsilon = grad_dca * dca_depsilon + grad_dcb * dcb_depsilon
        grad_dsigma = grad_dca * dca_dsigma + grad_dcb * dcb_dsigma
        return (
            grad_epsilon,
            grad_sigma,
            None,
            grad_depsilon,
            grad_dsigma,
            None,
            None,
        )


def prepare_born_material(
    epsilon: torch.Tensor,
    sigma: torch.Tensor,
    mu: torch.Tensor,
    depsilon: torch.Tensor,
    dsigma: torch.Tensor,
    dt: float,
    *,
    dimension: NativeDimension,
) -> tuple[torch.Tensor, ...]:
    """Prepare Born coefficients natively while preserving physical autograd."""
    return _NativeBornMaterialFunc.apply(
        epsilon,
        sigma,
        mu,
        depsilon,
        dsigma,
        dt,
        dimension,
    )


def _clone_param(param: torch.Tensor) -> torch.Tensor:
    return param.detach().clone().requires_grad_(True)


def _receiver_data_gradient(
    *,
    observed_data: torch.Tensor,
    misfit_fn: ReceiverMisfit,
    predicted_data: torch.Tensor,
    create_graph: bool,
) -> torch.Tensor:
    """Return the receiver-space objective gradient at ``predicted_data``."""
    loss = misfit_fn(predicted_data, observed_data)
    if loss.ndim != 0:
        raise ValueError("Receiver loss must return a scalar tensor.")
    return torch.autograd.grad(
        loss,
        predicted_data,
        create_graph=create_graph,
    )[0]


def _receiver_data_hvp(
    *,
    data_gradient: torch.Tensor,
    predicted_data: torch.Tensor,
    delta_predicted_data: torch.Tensor,
    retain_graph: bool = False,
) -> torch.Tensor:
    """Apply the receiver-space objective Hessian to ``delta_predicted_data``."""
    return torch.autograd.grad(
        data_gradient,
        predicted_data,
        grad_outputs=delta_predicted_data,
        retain_graph=retain_graph,
    )[0]


def _gauss_newton_receiver_hvp(
    *,
    params: tuple[torch.Tensor, ...],
    observed_data: torch.Tensor,
    misfit_fn: ReceiverMisfit,
    predicted_data: torch.Tensor,
    delta_predicted_data: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Apply ``J.T @ Phi'' @ J`` without differentiating the Born operator."""
    data_gradient = _receiver_data_gradient(
        observed_data=observed_data,
        misfit_fn=misfit_fn,
        predicted_data=predicted_data,
        create_graph=True,
    )
    data_hvp = _receiver_data_hvp(
        data_gradient=data_gradient,
        predicted_data=predicted_data,
        delta_predicted_data=delta_predicted_data,
    )
    return torch.autograd.grad(
        predicted_data,
        params,
        grad_outputs=data_hvp,
    )


def _second_order_receiver_vjp(
    *,
    params: tuple[torch.Tensor, ...],
    data_gradient: torch.Tensor,
    delta_predicted_data: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Apply the nonlinear-physics correction ``(D J[v]).T @ data_gradient``.

    ``data_gradient`` is detached deliberately: differentiating it would add
    the Gauss-Newton term, which belongs to :func:`_gauss_newton_receiver_hvp`.
    """
    return torch.autograd.grad(
        delta_predicted_data,
        params,
        grad_outputs=data_gradient.detach(),
    )


def _full_receiver_hvp_incremental_adjoint(
    *,
    params: tuple[torch.Tensor, ...],
    observed_data: torch.Tensor,
    misfit_fn: ReceiverMisfit,
    predicted_data: torch.Tensor,
    delta_predicted_data: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Apply the full HVP with one fused differentiated-adjoint traversal.

    Differentiating ``<Phi'(F(m)), J(m)v>`` produces both
    ``J.T @ Phi'' @ Jv`` and ``(D J[v]).T @ Phi'``.  The native Born backward
    implements the corresponding incremental-adjoint propagation and fuses
    both correlations into one reverse traversal.
    """
    data_gradient = _receiver_data_gradient(
        observed_data=observed_data,
        misfit_fn=misfit_fn,
        predicted_data=predicted_data,
        create_graph=True,
    )
    directional_objective = (data_gradient * delta_predicted_data).sum()
    return torch.autograd.grad(directional_objective, params)


def _directional_receiver_hvp(
    *,
    params: tuple[torch.Tensor, ...],
    observed_data: torch.Tensor,
    misfit_fn: ReceiverMisfit,
    predicted_data: torch.Tensor,
    delta_predicted_data: torch.Tensor,
    hessian_mode: str = "full",
    data_gradient: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """Compatibility dispatcher for receiver-space Hessian products."""
    if hessian_mode == "second_order":
        if data_gradient is None:
            raise ValueError(
                "data_gradient is required for hessian_mode='second_order'."
            )
        return _second_order_receiver_vjp(
            params=params,
            data_gradient=data_gradient,
            delta_predicted_data=delta_predicted_data,
        )
    if hessian_mode == "gauss_newton":
        return _gauss_newton_receiver_hvp(
            params=params,
            observed_data=observed_data,
            misfit_fn=misfit_fn,
            predicted_data=predicted_data,
            delta_predicted_data=delta_predicted_data,
        )
    if hessian_mode != "full":
        raise ValueError(
            "hessian_mode must be 'full', 'gauss_newton', or "
            f"'second_order', but got {hessian_mode!r}."
        )
    return _full_receiver_hvp_incremental_adjoint(
        params=params,
        observed_data=observed_data,
        misfit_fn=misfit_fn,
        predicted_data=predicted_data,
        delta_predicted_data=delta_predicted_data,
    )


def _directional_receiver_hvp_from_born(
    *,
    params: tuple[torch.Tensor, ...],
    direction_params: tuple[torch.Tensor, ...],
    observed_data: torch.Tensor,
    misfit_fn: ReceiverMisfit,
    predicted_data: torch.Tensor,
    delta_predicted_data: torch.Tensor,
    hessian_mode: str = "full",
) -> tuple[torch.Tensor, ...]:
    """Apply an HVP through the background and direction VJPs of one Born run."""
    if hessian_mode not in {"full", "gauss_newton"}:
        raise ValueError(
            f"hessian_mode must be 'full' or 'gauss_newton', but got {hessian_mode!r}."
        )

    data_variable = predicted_data.detach().requires_grad_(True)
    data_gradient = _receiver_data_gradient(
        observed_data=observed_data,
        misfit_fn=misfit_fn,
        predicted_data=data_variable,
        create_graph=True,
    )
    data_hvp = _receiver_data_hvp(
        data_gradient=data_gradient,
        predicted_data=data_variable,
        delta_predicted_data=delta_predicted_data.detach(),
    )
    gauss_newton = torch.autograd.grad(
        delta_predicted_data,
        direction_params,
        grad_outputs=data_hvp,
        retain_graph=hessian_mode == "full",
    )
    if hessian_mode == "gauss_newton":
        return gauss_newton

    correction = torch.autograd.grad(
        delta_predicted_data,
        params,
        grad_outputs=data_gradient.detach(),
    )
    return tuple(gn + second for gn, second in zip(gauss_newton, correction))


def _init_polarization_state(
    *,
    n_shots: int,
    n_poles: int,
    spatial_shape: tuple[int, ...],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    return torch.zeros((n_shots, n_poles, *spatial_shape), device=device, dtype=dtype)


def _debye_polarization_term(
    cp: torch.Tensor, polarization: torch.Tensor
) -> torch.Tensor:
    cp_view = cp.unsqueeze(0)
    return (cp_view * polarization).sum(dim=1)


def _pad_dispersion_for_model(
    dispersion: DebyeDispersion | None,
    *,
    model_shape: tuple[int, ...],
    total_pad: list[int],
    padded_size: tuple[int, ...],
    device: torch.device,
    dtype: torch.dtype,
) -> DebyeDispersion | None:
    if dispersion is None:
        return None

    def _pad_param(value: torch.Tensor | float) -> torch.Tensor | float:
        tensor = torch.as_tensor(value, device=device, dtype=dtype)
        model_ndim = len(model_shape)
        if tensor.ndim == 0:
            return tensor
        if tensor.ndim <= model_ndim:
            expanded = torch.broadcast_to(tensor, model_shape)
            return create_or_pad(
                expanded, total_pad, device, dtype, padded_size, mode="replicate"
            )
        if tensor.ndim == model_ndim + 1:
            padded = [
                create_or_pad(
                    torch.broadcast_to(tensor[pole], model_shape),
                    total_pad,
                    device,
                    dtype,
                    padded_size,
                    mode="replicate",
                )
                for pole in range(tensor.shape[0])
            ]
            return torch.stack(padded, dim=0)
        raise ValueError(
            "Debye dispersion parameters must be scalar, model-shaped, or "
            f"[n_poles, *model_shape], but got shape {tuple(tensor.shape)}."
        )

    return DebyeDispersion(
        delta_epsilon=_pad_param(dispersion.delta_epsilon),
        tau=_pad_param(dispersion.tau),
    )


def _resolve_model_batch_meta(
    epsilon: torch.Tensor,
    sigma: torch.Tensor,
    mu: torch.Tensor,
    *,
    spatial_ndim: int,
) -> dict[str, Any]:
    if epsilon.ndim == spatial_ndim:
        model_batched = False
        batch_size = 1
        spatial_shape = tuple(epsilon.shape)
    elif epsilon.ndim == spatial_ndim + 1:
        model_batched = True
        batch_size = int(epsilon.shape[0])
        spatial_shape = tuple(epsilon.shape[1:])
    else:
        raise RuntimeError(
            f"epsilon must be {spatial_ndim}D or {spatial_ndim + 1}D, "
            f"but got shape {tuple(epsilon.shape)}"
        )

    if sigma.shape != epsilon.shape:
        raise RuntimeError("sigma must have same shape as epsilon")
    if mu.shape != epsilon.shape:
        raise RuntimeError("mu must have same shape as epsilon")

    return {
        "model_batched": model_batched,
        "B": batch_size,
        "spatial_shape": spatial_shape,
    }


def _resolve_shot_tensor_S(
    name: str,
    tensor: torch.Tensor | None,
    *,
    B: int,
    tail_ndim: int,
) -> int | None:
    if tensor is None:
        return None
    if tensor.ndim == tail_ndim + 1:
        return int(tensor.shape[0])
    if tensor.ndim == tail_ndim + 2:
        if int(tensor.shape[0]) != B:
            raise RuntimeError(
                f"{name} leading batch dimension must match model batch size {B}, "
                f"but got shape {tuple(tensor.shape)}"
            )
        return int(tensor.shape[1])
    raise RuntimeError(
        f"{name} must have shape [S, ...] or [B, S, ...], "
        f"but got shape {tuple(tensor.shape)}"
    )


def _resolve_state_tensor_S(
    name: str,
    tensor: torch.Tensor | None,
    *,
    B: int,
    spatial_ndim: int,
) -> int | None:
    if tensor is None:
        return None
    if tensor.ndim == spatial_ndim:
        return None
    if tensor.ndim == spatial_ndim + 1:
        return int(tensor.shape[0])
    if tensor.ndim == spatial_ndim + 2:
        if int(tensor.shape[0]) != B:
            raise RuntimeError(
                f"{name} leading batch dimension must match model batch size {B}, "
                f"but got shape {tuple(tensor.shape)}"
            )
        return int(tensor.shape[1])
    raise RuntimeError(
        f"{name} must have shape [*spatial], [S, *spatial], or [B, S, *spatial], "
        f"but got shape {tuple(tensor.shape)}"
    )


def _structured_vmap_shot_in_dim(
    name: str,
    tensor: torch.Tensor | None,
    *,
    B: int,
    tail_ndim: int,
) -> int | None:
    if tensor is None:
        return None
    if tensor.ndim == tail_ndim + 1:
        return None
    if tensor.ndim == tail_ndim + 2:
        if int(tensor.shape[0]) != B:
            raise RuntimeError(
                f"{name} leading batch dimension must match model batch size {B}, "
                f"but got shape {tuple(tensor.shape)}"
            )
        return 0
    raise RuntimeError(
        f"{name} must have shape [S, ...] or [B, S, ...], "
        f"but got shape {tuple(tensor.shape)}"
    )


def _structured_vmap_state_in_dim(
    name: str,
    tensor: torch.Tensor | None,
    *,
    B: int,
    spatial_ndim: int,
) -> int | None:
    if tensor is None:
        return None
    if tensor.ndim in {spatial_ndim, spatial_ndim + 1}:
        return None
    if tensor.ndim == spatial_ndim + 2:
        if int(tensor.shape[0]) != B:
            raise RuntimeError(
                f"{name} leading batch dimension must match model batch size {B}, "
                f"but got shape {tuple(tensor.shape)}"
            )
        return 0
    raise RuntimeError(
        f"{name} must have shape [*spatial], [S, *spatial], or [B, S, *spatial], "
        f"but got shape {tuple(tensor.shape)}"
    )


def _normalize_shot_tensor(
    tensor: torch.Tensor | None,
    *,
    B: int,
    S: int,
    tail_ndim: int,
) -> torch.Tensor | None:
    if tensor is None:
        return None
    if tensor.ndim == tail_ndim + 1:
        if int(tensor.shape[0]) != S:
            raise RuntimeError(
                f"Expected shared shot tensor to have S={S}, but got shape {tuple(tensor.shape)}"
            )
        if B == 1:
            return tensor
        expand_shape = (B, *tensor.shape)
        return (
            tensor.unsqueeze(0)
            .expand(expand_shape)
            .reshape(B * S, *tensor.shape[1:])
            .contiguous()
        )
    if tensor.ndim == tail_ndim + 2:
        if int(tensor.shape[0]) != B or int(tensor.shape[1]) != S:
            raise RuntimeError(
                f"Expected per-model shot tensor to have shape [B={B}, S={S}, ...], "
                f"but got {tuple(tensor.shape)}"
            )
        if B == 1:
            return tensor.reshape(S, *tensor.shape[2:]).contiguous()
        return tensor.reshape(B * S, *tensor.shape[2:]).contiguous()
    raise RuntimeError(f"Unexpected shot tensor shape {tuple(tensor.shape)}")


def _normalize_state_tensor(
    tensor: torch.Tensor | None,
    *,
    B: int,
    S: int,
    spatial_ndim: int,
) -> torch.Tensor | None:
    if tensor is None:
        return None
    if tensor.ndim == spatial_ndim:
        if B == 1 and S == 1:
            return tensor
        return (
            tensor.reshape((1,) + tuple(tensor.shape))
            .expand(B * S, *tensor.shape)
            .contiguous()
        )
    if tensor.ndim == spatial_ndim + 1:
        if int(tensor.shape[0]) != S:
            raise RuntimeError(
                f"Expected shot-batched state tensor to have S={S}, but got {tuple(tensor.shape)}"
            )
        if B == 1:
            return tensor.contiguous()
        expand_shape = (B, *tensor.shape)
        return (
            tensor.unsqueeze(0)
            .expand(expand_shape)
            .reshape(B * S, *tensor.shape[1:])
            .contiguous()
        )
    if tensor.ndim == spatial_ndim + 2:
        if int(tensor.shape[0]) != B or int(tensor.shape[1]) != S:
            raise RuntimeError(
                f"Expected per-model state tensor to have shape [B={B}, S={S}, ...], "
                f"but got {tuple(tensor.shape)}"
            )
        if B == 1:
            return tensor.reshape(S, *tensor.shape[2:]).contiguous()
        return tensor.reshape(B * S, *tensor.shape[2:]).contiguous()
    raise RuntimeError(f"Unexpected state tensor shape {tuple(tensor.shape)}")


def _normalize_structured_batch(
    *,
    spatial_ndim: int,
    epsilon: torch.Tensor,
    sigma: torch.Tensor,
    mu: torch.Tensor,
    shot_tensors: dict[str, tuple[torch.Tensor | None, int]],
    state_tensors: dict[str, torch.Tensor | None] | None = None,
) -> dict[str, Any]:
    model_meta = _resolve_model_batch_meta(
        epsilon,
        sigma,
        mu,
        spatial_ndim=spatial_ndim,
    )
    B = int(model_meta["B"])
    model_batched = bool(model_meta["model_batched"])
    for name, (tensor, _) in shot_tensors.items():
        _validate_tensor_compatibility(
            epsilon,
            tensor,
            name,
            match_dtype=bool(tensor is not None and tensor.is_floating_point()),
        )
    for name, tensor in (state_tensors or {}).items():
        _validate_tensor_compatibility(epsilon, tensor, name)


    S_candidates: list[int] = []
    for name, (tensor, tail_ndim) in shot_tensors.items():
        value = _resolve_shot_tensor_S(name, tensor, B=B, tail_ndim=tail_ndim)
        if value is not None:
            S_candidates.append(value)
    for name, tensor in (state_tensors or {}).items():
        value = _resolve_state_tensor_S(name, tensor, B=B, spatial_ndim=spatial_ndim)
        if value is not None:
            S_candidates.append(value)

    if S_candidates:
        S = S_candidates[0]
        for candidate in S_candidates[1:]:
            if candidate != S:
                raise RuntimeError(
                    f"All shot-batched tensors must agree on S, but got {S_candidates}"
                )
    else:
        S = 1

    if model_batched:
        epsilon_exec = epsilon.repeat_interleave(S, dim=0).contiguous()
        sigma_exec = sigma.repeat_interleave(S, dim=0).contiguous()
        mu_exec = mu.repeat_interleave(S, dim=0).contiguous()
    else:
        epsilon_exec = epsilon
        sigma_exec = sigma
        mu_exec = mu

    normalized_shots = {
        name: _normalize_shot_tensor(tensor, B=B, S=S, tail_ndim=tail_ndim)
        for name, (tensor, tail_ndim) in shot_tensors.items()
    }
    normalized_states = {
        name: _normalize_state_tensor(tensor, B=B, S=S, spatial_ndim=spatial_ndim)
        for name, tensor in (state_tensors or {}).items()
    }

    return {
        "B": B,
        "S": S,
        "N": B * S,
        "model_batched": model_batched,
        "structured_output": model_batched and B > 1,
        "spatial_ndim": spatial_ndim,
        "epsilon": epsilon_exec,
        "sigma": sigma_exec,
        "mu": mu_exec,
        "shot_tensors": normalized_shots,
        "state_tensors": normalized_states,
    }


def _reshape_structured_wavefield(
    tensor: torch.Tensor,
    *,
    batch_meta: dict[str, Any],
) -> torch.Tensor:
    if not batch_meta["structured_output"] or tensor.numel() == 0:
        return tensor
    spatial_ndim = int(batch_meta["spatial_ndim"])
    return tensor.reshape(
        int(batch_meta["B"]),
        int(batch_meta["S"]),
        *tensor.shape[-spatial_ndim:],
    )


def _reshape_structured_receiver_amplitudes(
    tensor: torch.Tensor,
    *,
    batch_meta: dict[str, Any],
) -> torch.Tensor:
    if not batch_meta["structured_output"] or tensor.numel() == 0:
        return tensor
    return tensor.reshape(
        tensor.shape[0],
        int(batch_meta["B"]),
        int(batch_meta["S"]),
        *tensor.shape[2:],
    )


def _wrap_structured_callback(
    callback: Callback | None,
    *,
    batch_meta: dict[str, Any],
) -> Callback | None:
    if callback is None or not batch_meta["structured_output"]:
        return callback

    B = int(batch_meta["B"])
    S = int(batch_meta["S"])
    spatial_ndim = int(batch_meta["spatial_ndim"])
    N = int(batch_meta["N"])

    def _reshape_wavefield_tensor(tensor: torch.Tensor) -> torch.Tensor:
        if tensor.ndim < spatial_ndim + 1 or tensor.shape[0] != N:
            return tensor
        return tensor.reshape(B, S, *tensor.shape[-spatial_ndim:])

    def _reshape_model_tensor(tensor: torch.Tensor) -> torch.Tensor:
        if tensor.ndim == spatial_ndim + 1 and tensor.shape[0] == N:
            return tensor.reshape(B, S, *tensor.shape[1:])[:, 0].contiguous()
        if tensor.ndim == spatial_ndim + 2 and tensor.shape[:2] == (B, S):
            return tensor[:, 0].contiguous()
        return tensor

    def _reshape_gradient_tensor(tensor: torch.Tensor) -> torch.Tensor:
        if tensor.ndim == spatial_ndim + 1 and tensor.shape[0] == N:
            return tensor.reshape(B, S, *tensor.shape[1:]).sum(dim=1).contiguous()
        if tensor.ndim == spatial_ndim + 2 and tensor.shape[:2] == (B, S):
            return tensor.sum(dim=1).contiguous()
        return tensor

    def wrapped(state: CallbackState) -> None:
        wavefields = {
            name: _reshape_wavefield_tensor(value)
            if isinstance(value, torch.Tensor)
            else value
            for name, value in state._wavefields.items()
        }
        models = {
            name: _reshape_model_tensor(value)
            if isinstance(value, torch.Tensor)
            else value
            for name, value in state._models.items()
        }
        gradients = {
            name: _reshape_gradient_tensor(value)
            if isinstance(value, torch.Tensor)
            else value
            for name, value in state._gradients.items()
        }
        callback(
            CallbackState(
                dt=state.dt,
                step=state.step,
                nt=state.nt,
                wavefields=wavefields,
                models=models,
                gradients=gradients,
                fd_pad=list(state._fd_pad),
                pml_width=list(state._pml_width),
                is_backward=state.is_backward,
                grid_spacing=state._grid_spacing,
            )
        )

    return wrapped


__all__ = [
    "_debye_polarization_term",
    "_get_ctx_handle",
    "_init_polarization_state",
    "_make_compute_stream",
    "_make_storage_streams",
    "_normalize_structured_batch",
    "_pad_dispersion_for_model",
    "_reshape_structured_receiver_amplitudes",
    "_reshape_structured_wavefield",
    "_register_ctx_handle",
    "_release_ctx_handle",
    "_stream_handle",
    "_structured_vmap_shot_in_dim",
    "_structured_vmap_state_in_dim",
    "_wrap_structured_callback",
]
