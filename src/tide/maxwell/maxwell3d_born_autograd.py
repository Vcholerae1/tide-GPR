from collections.abc import Sequence
from typing import Any

import torch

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
)
from ..storage import SnapshotAllocator, resolve_snapshot_storage
from ..validation import validate_model_gradient_sampling_interval
from .common import (
    ReceiverMisfit,
    _clone_param,
    _directional_receiver_hvp,
    _directional_receiver_hvp_from_born,
    _make_compute_stream,
)


_PROFILE_ROLES = (
    EM3DBuffer.CPML_AZ,
    EM3DBuffer.CPML_BZ,
    EM3DBuffer.CPML_AZH,
    EM3DBuffer.CPML_BZH,
    EM3DBuffer.CPML_AY,
    EM3DBuffer.CPML_BY,
    EM3DBuffer.CPML_AYH,
    EM3DBuffer.CPML_BYH,
    EM3DBuffer.CPML_AX,
    EM3DBuffer.CPML_BX,
    EM3DBuffer.CPML_AXH,
    EM3DBuffer.CPML_BXH,
    EM3DBuffer.CPML_KZ,
    EM3DBuffer.CPML_KZH,
    EM3DBuffer.CPML_KY,
    EM3DBuffer.CPML_KYH,
    EM3DBuffer.CPML_KX,
    EM3DBuffer.CPML_KXH,
)
_BACKGROUND_ROLES = (
    EM3DBuffer.EX,
    EM3DBuffer.EY,
    EM3DBuffer.EZ,
    EM3DBuffer.HX,
    EM3DBuffer.HY,
    EM3DBuffer.HZ,
    EM3DBuffer.MEMORY_HZ_Y,
    EM3DBuffer.MEMORY_HY_Z,
    EM3DBuffer.MEMORY_HX_Z,
    EM3DBuffer.MEMORY_HZ_X,
    EM3DBuffer.MEMORY_HY_X,
    EM3DBuffer.MEMORY_HX_Y,
    EM3DBuffer.MEMORY_EY_Z,
    EM3DBuffer.MEMORY_EZ_Y,
    EM3DBuffer.MEMORY_EZ_X,
    EM3DBuffer.MEMORY_EX_Z,
    EM3DBuffer.MEMORY_EX_Y,
    EM3DBuffer.MEMORY_EY_X,
)
_TANGENT_ROLES = (
    EM3DBuffer.D_EX,
    EM3DBuffer.D_EY,
    EM3DBuffer.D_EZ,
    EM3DBuffer.D_HX,
    EM3DBuffer.D_HY,
    EM3DBuffer.D_HZ,
    EM3DBuffer.D_MEMORY_HZ_Y,
    EM3DBuffer.D_MEMORY_HY_Z,
    EM3DBuffer.D_MEMORY_HX_Z,
    EM3DBuffer.D_MEMORY_HZ_X,
    EM3DBuffer.D_MEMORY_HY_X,
    EM3DBuffer.D_MEMORY_HX_Y,
    EM3DBuffer.D_MEMORY_EY_Z,
    EM3DBuffer.D_MEMORY_EZ_Y,
    EM3DBuffer.D_MEMORY_EZ_X,
    EM3DBuffer.D_MEMORY_EX_Z,
    EM3DBuffer.D_MEMORY_EX_Y,
    EM3DBuffer.D_MEMORY_EY_X,
)
_LAMBDA_ROLES = (
    EM3DBuffer.LAMBDA_EX,
    EM3DBuffer.LAMBDA_EY,
    EM3DBuffer.LAMBDA_EZ,
    EM3DBuffer.LAMBDA_HX,
    EM3DBuffer.LAMBDA_HY,
    EM3DBuffer.LAMBDA_HZ,
    EM3DBuffer.MEMORY_LAMBDA_EY_Z,
    EM3DBuffer.MEMORY_LAMBDA_EZ_Y,
    EM3DBuffer.MEMORY_LAMBDA_EZ_X,
    EM3DBuffer.MEMORY_LAMBDA_EX_Z,
    EM3DBuffer.MEMORY_LAMBDA_EX_Y,
    EM3DBuffer.MEMORY_LAMBDA_EY_X,
    EM3DBuffer.MEMORY_LAMBDA_HZ_Y,
    EM3DBuffer.MEMORY_LAMBDA_HY_Z,
    EM3DBuffer.MEMORY_LAMBDA_HX_Z,
    EM3DBuffer.MEMORY_LAMBDA_HZ_X,
    EM3DBuffer.MEMORY_LAMBDA_HY_X,
    EM3DBuffer.MEMORY_LAMBDA_HX_Y,
)
_ETA_ROLES = (
    EM3DBuffer.ETA_EX,
    EM3DBuffer.ETA_EY,
    EM3DBuffer.ETA_EZ,
    EM3DBuffer.ETA_HX,
    EM3DBuffer.ETA_HY,
    EM3DBuffer.ETA_HZ,
    EM3DBuffer.MEMORY_ETA_EY_Z,
    EM3DBuffer.MEMORY_ETA_EZ_Y,
    EM3DBuffer.MEMORY_ETA_EZ_X,
    EM3DBuffer.MEMORY_ETA_EX_Z,
    EM3DBuffer.MEMORY_ETA_EX_Y,
    EM3DBuffer.MEMORY_ETA_EY_X,
    EM3DBuffer.MEMORY_ETA_HZ_Y,
    EM3DBuffer.MEMORY_ETA_HY_Z,
    EM3DBuffer.MEMORY_ETA_HX_Z,
    EM3DBuffer.MEMORY_ETA_HZ_X,
    EM3DBuffer.MEMORY_ETA_HY_X,
    EM3DBuffer.MEMORY_ETA_HX_Y,
)
_STORAGE_ROLES = (
    EM3DStorageRole.EX,
    EM3DStorageRole.EY,
    EM3DStorageRole.EZ,
    EM3DStorageRole.CURL_X,
    EM3DStorageRole.CURL_Y,
    EM3DStorageRole.CURL_Z,
    EM3DStorageRole.D_EX,
    EM3DStorageRole.D_EY,
    EM3DStorageRole.D_EZ,
    EM3DStorageRole.D_CURL_X,
    EM3DStorageRole.D_CURL_Y,
    EM3DStorageRole.D_CURL_Z,
)


def _role_values(
    roles: tuple[Any, ...], tensors: tuple[torch.Tensor, ...]
) -> dict[Any, torch.Tensor]:
    return dict(zip(roles, tensors, strict=True))


def _born_plan_config(
    meta: dict[str, Any],
    *,
    device: torch.device,
    dtype: torch.dtype,
    operation: NativeOperation,
    flags: NativePlanFlag,
    start_t: int,
):
    return make_plan_config(
        dimension=NativeDimension.EM3D,
        operation=operation,
        device=device,
        dtype=dtype,
        stencil=int(meta["accuracy"]),
        nt=int(meta["nt"]),
        n_shots=int(meta["n_shots"]),
        spatial_shape=(int(meta["nz"]), int(meta["ny"]), int(meta["nx"])),
        n_sources_per_shot=int(meta["n_sources"]),
        n_receivers_per_shot=int(meta["n_receivers"]),
        step_ratio=int(meta["step_ratio"]),
        start_t=start_t,
        pml=(
            int(meta["pml_z0"]),
            int(meta["pml_y0"]),
            int(meta["pml_x0"]),
            int(meta["pml_z1"]),
            int(meta["pml_y1"]),
            int(meta["pml_x1"]),
        ),
        reciprocal_spacing=(
            float(meta["rdz"]),
            float(meta["rdy"]),
            float(meta["rdx"]),
        ),
        dt=float(meta["dt"]),
        flags=flags,
        n_threads=int(meta["n_threads"]),
        source_component=int(meta["source_component_idx"]),
        receiver_component=int(meta["receiver_component_idx"]),
    )


def _born_storage(
    stores: tuple[torch.Tensor, ...], storage_format: int, shot_bytes: int
):
    return make_native_storage(
        _role_values(_STORAGE_ROLES, stores),
        storage_format=storage_format,
        shot_bytes=shot_bytes,
    )


def _born_flags(
    *,
    ca_requires_grad: bool,
    cb_requires_grad: bool,
    dca_requires_grad: bool,
    dcb_requires_grad: bool,
    store_electric: bool = False,
    store_curl: bool = False,
) -> NativePlanFlag:
    flags = NativePlanFlag(0)
    if ca_requires_grad:
        flags |= NativePlanFlag.CA_REQUIRES_GRAD
    if cb_requires_grad:
        flags |= NativePlanFlag.CB_REQUIRES_GRAD
    if dca_requires_grad:
        flags |= NativePlanFlag.DCA_REQUIRES_GRAD
    if dcb_requires_grad:
        flags |= NativePlanFlag.DCB_REQUIRES_GRAD
    if store_electric:
        flags |= NativePlanFlag.STORE_ELECTRIC
    if store_curl:
        flags |= NativePlanFlag.STORE_CURL
    return flags


class Born3DForwardFunc(torch.autograd.Function):
    """Autograd function for the native 3D Born operator."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        dca: torch.Tensor,
        dcb: torch.Tensor,
        ca: torch.Tensor,
        cb: torch.Tensor,
        cq: torch.Tensor,
        f0: torch.Tensor,
        df: torch.Tensor,
        profiles: tuple[torch.Tensor, ...],
        indices: tuple[torch.Tensor, torch.Tensor],
        background_wavefields: tuple[torch.Tensor, ...],
        scattered_wavefields: tuple[torch.Tensor, ...],
        meta: dict[str, Any],
    ) -> tuple[torch.Tensor, ...]:
        device = dca.device
        dtype = dca.dtype
        nt = int(meta["nt"])
        n_shots = int(meta["n_shots"])
        nz = int(meta["nz"])
        ny = int(meta["ny"])
        nx = int(meta["nx"])
        n_receivers = int(meta["n_receivers"])
        step_ratio = max(1, int(meta.get("step_ratio", 1)))
        if nt > 0:
            step_ratio = min(step_ratio, nt)

        dca_requires_grad = bool(dca.requires_grad)
        dcb_requires_grad = bool(dcb.requires_grad)
        ca_requires_grad = bool(ca.requires_grad)
        cb_requires_grad = bool(cb.requires_grad)
        f0_requires_grad = bool(f0.requires_grad)
        df_requires_grad = bool(df.requires_grad)
        background_grad_required = (
            ca_requires_grad or cb_requires_grad or f0_requires_grad
        )
        store_e_needed = dca_requires_grad or ca_requires_grad
        store_curl_needed = dcb_requires_grad or cb_requires_grad
        needs_storage = store_e_needed or store_curl_needed

        if n_receivers > 0:
            receiver_amplitudes = torch.zeros(
                nt, n_shots, n_receivers, device=device, dtype=dtype
            )
            background_receiver_amplitudes = (
                torch.zeros_like(receiver_amplitudes)
                if meta.get("return_background_receiver_amplitudes", False)
                else torch.empty(0, device=device, dtype=dtype)
            )
        else:
            receiver_amplitudes = torch.empty(0, device=device, dtype=dtype)
            background_receiver_amplitudes = torch.empty(0, device=device, dtype=dtype)

        storage_spec = resolve_snapshot_storage(
            storage_mode="device",
            storage_compression=(
                meta.get("storage_compression", False) if needs_storage else False
            ),
            dtype=dtype,
            device=device,
            nt=nt,
            step_ratio=step_ratio,
            shot_shape=(n_shots, nz, ny, nx),
            enabled=needs_storage,
        )
        if needs_storage and storage_spec.format != 0 and device.type != "cuda":
            raise NotImplementedError(
                "3D Born BF16 snapshot storage is currently supported only on CUDA."
            )
        snapshot_allocator = SnapshotAllocator(storage_spec, device)
        stores = (
            *snapshot_allocator.group(3, store_e_needed),
            *snapshot_allocator.group(3, store_curl_needed),
            *snapshot_allocator.group(3, ca_requires_grad),
            *snapshot_allocator.group(3, cb_requires_grad),
        )
        native_storage = _born_storage(
            stores,
            storage_spec.format,
            storage_spec.shot_bytes if needs_storage else 0,
        )
        flags = _born_flags(
            ca_requires_grad=ca_requires_grad,
            cb_requires_grad=cb_requires_grad,
            dca_requires_grad=dca_requires_grad,
            dcb_requires_grad=dcb_requires_grad,
            store_electric=store_e_needed,
            store_curl=store_curl_needed,
        )

        buffer_values = {
            EM3DBuffer.CA: ca,
            EM3DBuffer.CB: cb,
            EM3DBuffer.CQ: cq,
            EM3DBuffer.DCA: dca,
            EM3DBuffer.DCB: dcb,
            EM3DBuffer.SOURCE: f0,
            EM3DBuffer.D_SOURCE: df,
            EM3DBuffer.D_RECEIVER: receiver_amplitudes,
            EM3DBuffer.BACKGROUND_RECEIVER: background_receiver_amplitudes,
            EM3DBuffer.SOURCE_INDEX: indices[0],
            EM3DBuffer.RECEIVER_INDEX: indices[1],
        }
        buffer_values.update(_role_values(_PROFILE_ROLES, profiles))
        buffer_values.update(_role_values(_BACKGROUND_ROLES, background_wavefields))
        buffer_values.update(_role_values(_TANGENT_ROLES, scattered_wavefields))
        native_buffers = make_native_buffer_set(buffer_values)
        compute_stream_handle, stream_keepalive = _make_compute_stream(device)
        native_workspace = make_native_workspace({}, stream=compute_stream_handle)
        plan_meta = dict(meta)
        plan_meta["step_ratio"] = step_ratio
        operation = (
            NativeOperation.SECOND_VJP
            if background_grad_required
            else NativeOperation.JVP
        )
        config = _born_plan_config(
            plan_meta,
            device=device,
            dtype=dtype,
            operation=operation,
            flags=flags,
            start_t=0,
        )
        with NativeExecutionPlan(config) as plan:
            plan.execute_forward(
                native_buffers,
                storage=native_storage,
                workspace=native_workspace,
            )

        ctx.save_for_backward(
            dca,
            dcb,
            ca,
            cb,
            cq,
            f0,
            df,
            *profiles,
            *indices,
            *stores,
        )
        ctx.meta = {
            "dt": float(meta["dt"]),
            "nt": nt,
            "n_shots": n_shots,
            "nz": nz,
            "ny": ny,
            "nx": nx,
            "n_sources": int(meta["n_sources"]),
            "n_receivers": n_receivers,
            "accuracy": int(meta["accuracy"]),
            "pml_z0": int(meta["pml_z0"]),
            "pml_y0": int(meta["pml_y0"]),
            "pml_x0": int(meta["pml_x0"]),
            "pml_z1": int(meta["pml_z1"]),
            "pml_y1": int(meta["pml_y1"]),
            "pml_x1": int(meta["pml_x1"]),
            "source_component_idx": int(meta["source_component_idx"]),
            "receiver_component_idx": int(meta["receiver_component_idx"]),
            "step_ratio": step_ratio,
            "n_threads": int(meta["n_threads"]),
            "rdz": float(meta["rdz"]),
            "rdy": float(meta["rdy"]),
            "rdx": float(meta["rdx"]),
            "storage_format": storage_spec.format,
            "shot_bytes_uncomp": storage_spec.shot_bytes if needs_storage else 0,
            "dca_requires_grad": dca_requires_grad,
            "dcb_requires_grad": dcb_requires_grad,
            "ca_requires_grad": ca_requires_grad,
            "cb_requires_grad": cb_requires_grad,
            "f0_requires_grad": f0_requires_grad,
            "df_requires_grad": df_requires_grad,
            "background_grad_required": background_grad_required,
        }
        ctx.stream_keepalive = stream_keepalive
        ctx.snapshot_allocator = snapshot_allocator
        ctx.set_materialize_grads(False)

        return (
            *scattered_wavefields,
            receiver_amplitudes,
            background_receiver_amplitudes,
        )

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, *grad_outputs: torch.Tensor | None
    ) -> tuple[torch.Tensor | None, ...]:
        saved = ctx.saved_tensors
        dca, dcb, ca, cb, cq, f0, df = saved[:7]
        profiles = saved[7:25]
        indices = saved[25:27]
        stores = saved[27:39]
        meta = ctx.meta
        device = ca.device
        dtype = ca.dtype
        nt = int(meta["nt"])
        n_shots = int(meta["n_shots"])
        nz = int(meta["nz"])
        ny = int(meta["ny"])
        nx = int(meta["nx"])
        n_sources = int(meta["n_sources"])
        field_shape = (n_shots, nz, ny, nx)
        model_shape = (nz, ny, nx)

        grad_r, grad_background_r = grad_outputs[-2:]
        needs_tangent_backward = grad_r is not None and grad_r.numel() > 0
        needs_background_backward = (
            grad_background_r is not None
            and grad_background_r.numel() > 0
            and meta["background_grad_required"]
        )
        if not (needs_tangent_backward or needs_background_backward):
            return (None,) * 12
        needs_second_vjp = needs_tangent_backward and meta["background_grad_required"]

        grad_dca = (
            torch.zeros(model_shape, device=device, dtype=dtype)
            if needs_tangent_backward and meta["dca_requires_grad"]
            else None
        )
        grad_dcb = (
            torch.zeros(model_shape, device=device, dtype=dtype)
            if needs_tangent_backward and meta["dcb_requires_grad"]
            else None
        )
        grad_ca = (
            torch.zeros(model_shape, device=device, dtype=dtype)
            if meta["ca_requires_grad"]
            else None
        )
        grad_cb = (
            torch.zeros(model_shape, device=device, dtype=dtype)
            if meta["cb_requires_grad"]
            else None
        )
        grad_f0 = (
            torch.zeros_like(f0) if meta["f0_requires_grad"] and n_sources > 0 else None
        )
        grad_df = (
            torch.zeros_like(df)
            if needs_tangent_backward and meta["df_requires_grad"] and n_sources > 0
            else None
        )
        lambda_state = tuple(
            torch.zeros(field_shape, device=device, dtype=dtype)
            for _ in range(18 if needs_tangent_backward or device.type != "cuda" else 6)
        )
        compute_stream_handle, stream_keepalive = _make_compute_stream(device)
        ctx.stream_keepalive = stream_keepalive
        native_storage = _born_storage(
            stores, int(meta["storage_format"]), int(meta["shot_bytes_uncomp"])
        )
        common_buffers = {
            EM3DBuffer.CA: ca,
            EM3DBuffer.CB: cb,
            EM3DBuffer.CQ: cq,
            EM3DBuffer.SOURCE_INDEX: indices[0],
            EM3DBuffer.RECEIVER_INDEX: indices[1],
        }
        common_buffers.update(_role_values(_PROFILE_ROLES, profiles))
        flags = _born_flags(
            ca_requires_grad=bool(meta["ca_requires_grad"]),
            cb_requires_grad=bool(meta["cb_requires_grad"]),
            dca_requires_grad=bool(meta["dca_requires_grad"]),
            dcb_requires_grad=bool(meta["dcb_requires_grad"]),
        )

        def execute_native_vjp(
            operation: NativeOperation,
            buffer_values: dict,
            workspace_values: dict,
        ) -> None:
            config = _born_plan_config(
                meta,
                device=device,
                dtype=dtype,
                operation=operation,
                flags=flags,
                start_t=nt,
            )
            native_buffers = make_native_buffer_set(common_buffers | buffer_values)
            native_workspace = make_native_workspace(
                workspace_values, stream=compute_stream_handle
            )
            with NativeExecutionPlan(config) as plan:
                plan.execute_vjp(native_buffers, native_storage, native_workspace)

        if needs_tangent_backward:
            needs_shot_reduction = n_shots > 1 and (
                needs_second_vjp or device.type != "cuda"
            )
            grad_dca_shot = (
                torch.zeros(field_shape, device=device, dtype=dtype)
                if grad_dca is not None and needs_shot_reduction
                else None
            )
            grad_dcb_shot = (
                torch.zeros(field_shape, device=device, dtype=dtype)
                if grad_dcb is not None and needs_shot_reduction
                else None
            )
            buffer_values = {
                EM3DBuffer.DCA: dca,
                EM3DBuffer.DCB: dcb,
                EM3DBuffer.SOURCE: f0,
                EM3DBuffer.D_SOURCE: df,
                EM3DBuffer.GRAD_RECEIVER: grad_r.contiguous(),
                EM3DBuffer.GRAD_D_SOURCE: grad_df,
                EM3DBuffer.GRAD_DCA: grad_dca,
                EM3DBuffer.GRAD_DCB: grad_dcb,
            }
            buffer_values.update(_role_values(_LAMBDA_ROLES, lambda_state))
            scratch_planes = (
                (24 if needs_second_vjp else 12) if device.type == "cuda" else 6
            )
            adjoint_memory_scratch = torch.empty(
                (scratch_planes, *field_shape), device=device, dtype=dtype
            )
            workspace_values = {
                EM3DWorkspaceRole.ADJOINT_MEMORY: adjoint_memory_scratch,
                EM3DWorkspaceRole.GRAD_DCA_PER_SHOT: grad_dca_shot,
                EM3DWorkspaceRole.GRAD_DCB_PER_SHOT: grad_dcb_shot,
            }
            if needs_second_vjp:
                eta_state = tuple(
                    torch.zeros(field_shape, device=device, dtype=dtype)
                    for _ in range(18)
                )
                grad_ca_shot = (
                    torch.zeros(field_shape, device=device, dtype=dtype)
                    if grad_ca is not None and needs_shot_reduction
                    else None
                )
                grad_cb_shot = (
                    torch.zeros(field_shape, device=device, dtype=dtype)
                    if grad_cb is not None and needs_shot_reduction
                    else None
                )
                eta_sources = tuple(
                    torch.zeros(field_shape, device=device, dtype=dtype)
                    if device.type == "cuda"
                    else None
                    for _ in range(3)
                )
                buffer_values.update(_role_values(_ETA_ROLES, eta_state))
                buffer_values.update(
                    {
                        EM3DBuffer.GRAD_BACKGROUND_SOURCE: grad_f0,
                        EM3DBuffer.GRAD_CA: grad_ca,
                        EM3DBuffer.GRAD_CB: grad_cb,
                    }
                )
                workspace_values.update(
                    {
                        EM3DWorkspaceRole.GRAD_CA_PER_SHOT: grad_ca_shot,
                        EM3DWorkspaceRole.GRAD_CB_PER_SHOT: grad_cb_shot,
                        EM3DWorkspaceRole.ETA_SOURCE_EX: eta_sources[0],
                        EM3DWorkspaceRole.ETA_SOURCE_EY: eta_sources[1],
                        EM3DWorkspaceRole.ETA_SOURCE_EZ: eta_sources[2],
                    }
                )
            execute_native_vjp(
                NativeOperation.SECOND_VJP if needs_second_vjp else NativeOperation.JVP,
                buffer_values,
                workspace_values,
            )

        if needs_background_backward:
            # The ordinary adjoint consumes the Born forward's untransformed
            # electric/curl histories, so its outputs are coefficient VJPs.
            # Leave ZERO_GRAD_ON_ENTRY unset to add to the tangent contribution.
            if needs_tangent_backward:
                for state in (
                    lambda_state[:6] if device.type == "cuda" else lambda_state
                ):
                    state.zero_()
            if device.type == "cuda":
                compact_layout = _CompactCPMLLayout(
                    n_shots,
                    model_shape,
                    (
                        (int(meta["pml_z0"]), int(meta["pml_z1"])),
                        (int(meta["pml_y0"]), int(meta["pml_y1"])),
                        (int(meta["pml_x0"]), int(meta["pml_x1"])),
                    ),
                )
                lambda_state = (
                    *lambda_state[:6],
                    *(
                        compact_layout.zeros(axis, device=device, dtype=dtype)
                        for axis in (0, 1, 2, 0, 1, 2, 1, 0, 0, 2, 2, 1)
                    ),
                )
                adjoint_memory_scratch = torch.empty(
                    sum(state.numel() for state in lambda_state[6:]),
                    device=device,
                    dtype=dtype,
                )
            else:
                adjoint_memory_scratch = torch.empty(
                    (6, *field_shape), device=device, dtype=dtype
                )
            grad_ca_shot = (
                torch.zeros(field_shape, device=device, dtype=dtype)
                if grad_ca is not None and device.type != "cuda" and n_shots > 1
                else None
            )
            grad_cb_shot = (
                torch.zeros(field_shape, device=device, dtype=dtype)
                if grad_cb is not None and device.type != "cuda" and n_shots > 1
                else None
            )
            # Source samples are assigned, rather than accumulated, by the
            # ordinary adjoint. Keep both receiver outputs' source cotangents.
            grad_background_f0 = (
                torch.empty_like(f0)
                if grad_f0 is not None and needs_second_vjp
                else grad_f0
            )
            buffer_values = {
                EM3DBuffer.GRAD_RECEIVER: grad_background_r.contiguous(),
                EM3DBuffer.GRAD_SOURCE: grad_background_f0,
                EM3DBuffer.GRAD_CA: grad_ca,
                EM3DBuffer.GRAD_CB: grad_cb,
            }
            buffer_values.update(_role_values(_LAMBDA_ROLES, lambda_state))
            execute_native_vjp(
                NativeOperation.VJP,
                buffer_values,
                {
                    EM3DWorkspaceRole.ADJOINT_MEMORY: adjoint_memory_scratch,
                    EM3DWorkspaceRole.GRAD_CA_PER_SHOT: grad_ca_shot,
                    EM3DWorkspaceRole.GRAD_CB_PER_SHOT: grad_cb_shot,
                },
            )
            if grad_f0 is not None and needs_second_vjp:
                grad_f0.add_(grad_background_f0)

        # f0 and df already include coefficient/source scaling in the caller;
        # returning their raw injection VJPs lets autograd apply that chain once.
        return (
            grad_dca.unsqueeze(0) if grad_dca is not None else None,
            grad_dcb.unsqueeze(0) if grad_dcb is not None else None,
            grad_ca.unsqueeze(0) if grad_ca is not None else None,
            grad_cb.unsqueeze(0) if grad_cb is not None else None,
            None,
            grad_f0,
            grad_df,
            None,
            None,
            None,
            None,
            None,
        )


def maxwell3d_receiver_hvp_naive(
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
    source_component: str = "ey",
    receiver_component: str = "ey",
    hessian_mode: str = "full",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference 3D receiver-space HVP on the Python Maxwell/Born path."""
    if vepsilon is None and vsigma is None:
        raise ValueError("At least one of vepsilon or vsigma must be provided.")
    model_gradient_sampling_interval = validate_model_gradient_sampling_interval(
        model_gradient_sampling_interval
    )
    if model_gradient_sampling_interval not in {0, 1}:
        raise NotImplementedError(
            "Python 3D HVP currently requires model_gradient_sampling_interval in {0, 1}."
        )

    from .maxwell3d_born import born3d

    epsilon_req = _clone_param(epsilon)
    sigma_req = _clone_param(sigma)
    mu_fixed = mu.detach()
    if vepsilon is None:
        vepsilon = torch.zeros_like(epsilon_req)
    if vsigma is None:
        vsigma = torch.zeros_like(sigma_req)

    born_outputs = born3d(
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
        source_component=source_component,
        receiver_component=receiver_component,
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


def maxwell3d_receiver_hvp_native(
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
    source_component: str = "ey",
    receiver_component: str = "ey",
    hessian_mode: str = "full",
) -> tuple[torch.Tensor, torch.Tensor]:
    """3D receiver-space HVP through the native Maxwell/Born forward paths."""
    if vepsilon is None and vsigma is None:
        raise ValueError("At least one of vepsilon or vsigma must be provided.")
    model_gradient_sampling_interval = validate_model_gradient_sampling_interval(
        model_gradient_sampling_interval
    )
    if epsilon.device.type not in {"cpu", "cuda"}:
        raise NotImplementedError("Native 3D HVP currently supports CPU and CUDA only.")

    from .maxwell3d_born import born3d

    epsilon_req = _clone_param(epsilon)
    sigma_req = _clone_param(sigma)
    mu_fixed = mu.detach()
    vepsilon_req = _clone_param(
        torch.zeros_like(epsilon_req) if vepsilon is None else vepsilon
    )
    vsigma_req = _clone_param(torch.zeros_like(sigma_req) if vsigma is None else vsigma)
    storage_compression = (
        "bf16"
        if epsilon_req.device.type == "cuda" and epsilon_req.dtype == torch.float32
        else False
    )
    use_incremental_adjoint = hessian_mode == "full"
    born_epsilon = epsilon_req if use_incremental_adjoint else epsilon_req.detach()
    born_sigma = sigma_req if use_incremental_adjoint else sigma_req.detach()
    born_source_amplitude = (
        source_amplitude
        if use_incremental_adjoint or source_amplitude is None
        else source_amplitude.detach()
    )

    born_outputs = born3d(
        born_epsilon,
        born_sigma,
        mu_fixed,
        grid_spacing=grid_spacing,
        dt=dt,
        source_amplitude=born_source_amplitude,
        source_location=source_location,
        receiver_location=receiver_location,
        bg_receiver_location=receiver_location,
        depsilon=vepsilon_req,
        dsigma=vsigma_req,
        stencil=stencil,
        pml_width=pml_width,
        max_vel=max_vel,
        nt=nt,
        model_gradient_sampling_interval=model_gradient_sampling_interval,
        linearize_source=linearize_source,
        source_component=source_component,
        receiver_component=receiver_component,
        python_backend=False,
        storage_mode="device",
        storage_compression=storage_compression,
    )
    predicted_data = born_outputs[-2]
    delta_predicted_data = born_outputs[-1]
    hvp_epsilon, hvp_sigma = _directional_receiver_hvp_from_born(
        params=(epsilon_req, sigma_req),
        direction_params=(vepsilon_req, vsigma_req),
        observed_data=observed_data,
        misfit_fn=misfit_fn,
        predicted_data=predicted_data,
        delta_predicted_data=delta_predicted_data,
        hessian_mode=hessian_mode,
    )
    return hvp_epsilon, hvp_sigma


__all__ = [
    "Born3DForwardFunc",
    "maxwell3d_receiver_hvp_naive",
    "maxwell3d_receiver_hvp_native",
]
