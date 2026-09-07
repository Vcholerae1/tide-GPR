from __future__ import annotations

import importlib
import pytest
import tide
import torch
from numerical_utils import MaxwellExample, make_maxwell3d_example, make_tm2d_example
from tide import backend_utils
from tide.maxwell.maxwell3d_born_autograd import (
    maxwell3d_receiver_hvp_naive,
    maxwell3d_receiver_hvp_native,
)
from tide.maxwell.tm2d_born_autograd import (
    tm2d_receiver_hvp_naive,
    tm2d_receiver_hvp_native,
)

# --- test_hvp_naive.py ---


def _nonlinear_receiver_misfit(
    predicted: torch.Tensor, observed: torch.Tensor
) -> torch.Tensor:
    residual = predicted - observed
    return 0.5 * residual.square().sum() + 0.01 * predicted.sin().sum()


def _assert_relative_norm_close(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    rtol: float,
) -> None:
    diff = torch.linalg.norm(actual - expected)
    ref = torch.linalg.norm(expected)
    rel = float((diff / (ref + 1e-30)).detach())
    assert rel < rtol, f"relative HVP error {rel} exceeds tolerance {rtol}"


def _assert_finite_nonzero_hvp(*parts: torch.Tensor) -> None:
    flat = torch.cat([part.reshape(-1).double().cpu() for part in parts])
    assert torch.isfinite(flat).all()
    assert flat.norm() > 0


def _fail_if_separate_forward_is_called(*args, **kwargs):
    del args, kwargs
    raise AssertionError("HVP must obtain the background trace from its Born pass")


def _exact_hvp(
    example: MaxwellExample,
    *,
    vepsilon: torch.Tensor,
    vsigma: torch.Tensor,
    observed_data: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    epsilon = example.epsilon.clone().requires_grad_(True)
    sigma = example.sigma.clone().requires_grad_(True)
    predicted = example.run(
        epsilon=epsilon,
        sigma=sigma,
        python_backend=True,
    )[-1]
    loss = _nonlinear_receiver_misfit(predicted, observed_data)
    grad_epsilon, grad_sigma = torch.autograd.grad(
        loss,
        (epsilon, sigma),
        create_graph=True,
    )
    directional = (grad_epsilon * vepsilon).sum() + (grad_sigma * vsigma).sum()
    return torch.autograd.grad(directional, (epsilon, sigma))


def test_tm2d_receiver_hvp_naive_matches_exact_nested_autodiff():
    example = make_tm2d_example(
        shape=(8, 9),
        nt=12,
        grid_spacing=0.02,
        dt=4e-11,
        frequency=90e6,
        dtype=torch.float64,
        sigma=5e-4,
        source_location=(4, 3),
        receiver_locations=((4, 4), (4, 5)),
        pml_width=2,
        stencil=2,
    )
    epsilon = example.epsilon.clone()
    epsilon[3:5, 3:5] = 4.3
    example = example.updated(epsilon=epsilon)
    observed_data = example.receiver_zeros()

    torch.manual_seed(0)
    vepsilon = 0.03 * torch.randn_like(example.epsilon)
    vepsilon = vepsilon / vepsilon.abs().amax()
    vsigma = 0.02 * torch.randn_like(example.sigma)
    vsigma = vsigma / vsigma.abs().amax()

    exact = _exact_hvp(
        example,
        vepsilon=vepsilon,
        vsigma=vsigma,
        observed_data=observed_data,
    )
    actual = tm2d_receiver_hvp_naive(
        example.epsilon,
        example.sigma,
        example.mu,
        vepsilon=vepsilon,
        vsigma=vsigma,
        grid_spacing=example.grid_spacing,
        dt=example.dt,
        source_amplitude=example.source_amplitude,
        source_location=example.source_location,
        receiver_location=example.receiver_location,
        observed_data=observed_data,
        misfit_fn=_nonlinear_receiver_misfit,
        pml_width=example.pml_width,
        stencil=example.stencil,
    )

    for actual_part, exact_part in zip(actual, exact, strict=True):
        _assert_relative_norm_close(actual_part, exact_part, rtol=1e-6)


def test_tm2d_receiver_hvp_naive_does_not_run_a_separate_forward(monkeypatch):
    case = _build_tm2d_native_example()
    forward_module = importlib.import_module("tide.maxwell.tm2d")
    monkeypatch.setattr(
        forward_module,
        "maxwelltm",
        _fail_if_separate_forward_is_called,
    )

    result = tm2d_receiver_hvp_naive(
        case.epsilon,
        case.sigma,
        case.mu,
        vepsilon=case.vepsilon,
        vsigma=case.vsigma,
        grid_spacing=case.grid_spacing,
        dt=case.dt,
        source_amplitude=case.source_amplitude,
        source_location=case.source_location,
        receiver_location=case.receiver_location,
        observed_data=case.observed_data,
        misfit_fn=_nonlinear_receiver_misfit,
        pml_width=2,
        stencil=2,
    )

    _assert_finite_nonzero_hvp(*result)


def test_tm2d_full_and_gauss_newton_hvp_match_at_zero_least_squares_residual():
    case = _build_tm2d_native_example()
    predicted = tide.maxwell._kernel_api.maxwelltm(
        case.epsilon,
        case.sigma,
        case.mu,
        grid_spacing=case.grid_spacing,
        dt=case.dt,
        source_amplitude=case.source_amplitude,
        source_location=case.source_location,
        receiver_location=case.receiver_location,
        pml_width=2,
        stencil=2,
        python_backend=True,
    )[-1].detach()

    common = {
        "epsilon": case.epsilon,
        "sigma": case.sigma,
        "mu": case.mu,
        "vepsilon": case.vepsilon,
        "vsigma": case.vsigma,
        "grid_spacing": case.grid_spacing,
        "dt": case.dt,
        "source_amplitude": case.source_amplitude,
        "source_location": case.source_location,
        "receiver_location": case.receiver_location,
        "observed_data": predicted,
        "misfit_fn": lambda actual, observed: 0.5 * (actual - observed).square().sum(),
        "pml_width": 2,
        "stencil": 2,
    }
    full = tm2d_receiver_hvp_naive(**common, hessian_mode="full")
    gauss_newton = tm2d_receiver_hvp_naive(
        **common,
        hessian_mode="gauss_newton",
    )

    for full_part, gn_part in zip(full, gauss_newton):
        torch.testing.assert_close(full_part, gn_part, rtol=1e-8, atol=1e-12)


def test_tm2d_gauss_newton_hvp_is_symmetric_positive_semidefinite():
    case = _build_tm2d_native_example()
    generator = torch.Generator().manual_seed(17)
    u = (case.vepsilon, case.vsigma)
    v = (
        torch.randn(case.epsilon.shape, generator=generator, dtype=torch.float64),
        torch.randn(case.sigma.shape, generator=generator, dtype=torch.float64),
    )

    def apply(direction: tuple[torch.Tensor, torch.Tensor]):
        return tm2d_receiver_hvp_naive(
            case.epsilon,
            case.sigma,
            case.mu,
            vepsilon=direction[0],
            vsigma=direction[1],
            grid_spacing=case.grid_spacing,
            dt=case.dt,
            source_amplitude=case.source_amplitude,
            source_location=case.source_location,
            receiver_location=case.receiver_location,
            observed_data=case.observed_data,
            misfit_fn=lambda actual, observed: 0.5 * (actual - observed).square().sum(),
            pml_width=2,
            stencil=2,
            hessian_mode="gauss_newton",
        )

    hu = apply(u)
    hv = apply(v)
    lhs = sum(torch.sum(left * right) for left, right in zip(u, hv, strict=True))
    rhs = sum(torch.sum(left * right) for left, right in zip(hu, v, strict=True))
    scale = torch.maximum(lhs.abs(), rhs.abs())
    assert scale > 0.0
    assert float((lhs - rhs).abs() / scale) <= 1.0e-6
    quadratic = sum(
        torch.sum(direction * product) for direction, product in zip(u, hu, strict=True)
    )
    direction_norm_sq = sum(torch.sum(direction.square()) for direction in u)
    assert float(quadratic) >= -1.0e-10 * float(direction_norm_sq)


@torch.no_grad()
def _build_tm2d_native_example(
    device: torch.device = torch.device("cpu"),
) -> MaxwellExample:
    example = make_tm2d_example(
        shape=(8, 9),
        nt=12,
        grid_spacing=0.02,
        dt=4e-11,
        frequency=90e6,
        dtype=torch.float64,
        device=device,
        sigma=5e-4,
        source_location=(4, 3),
        receiver_locations=((4, 4), (4, 5)),
        pml_width=2,
        stencil=2,
    )
    epsilon = example.epsilon.clone()
    epsilon[3:5, 3:5] = 4.3
    torch.manual_seed(4)
    vepsilon = 0.03 * torch.randn_like(epsilon)
    vsigma = 0.02 * torch.randn_like(example.sigma)
    return example.updated(
        epsilon=epsilon,
        vepsilon=vepsilon / vepsilon.abs().amax(),
        vsigma=vsigma / vsigma.abs().amax(),
        observed_data=example.receiver_zeros(),
    )


@pytest.fixture(params=["interior", "pml_edges"])
def public_tm2d_derivative_case(request, device):
    return _make_public_tm2d_derivative_case(request.param == "pml_edges", device)


def _make_public_tm2d_derivative_case(edge_active, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required for FP64 derivative regressions")
    case = make_tm2d_example(
        shape=(8, 9),
        nt=72,
        grid_spacing=0.02,
        dt=4e-11,
        frequency=600e6,
        peak_time=8 * 4e-11,
        dtype=torch.float64,
        device=device,
        sigma=5e-3,
        source_location=(3, 3),
        receiver_locations=((0, 3), (7, 4), (3, 0), (4, 8), (3, 5)),
        pml_width=3 if edge_active else 0,
        stencil=2,
    )
    generator = torch.Generator().manual_seed(2026)

    def random_field(scale):
        return scale * torch.randn(
            case.epsilon.shape, generator=generator, dtype=torch.float64
        ).to(case.epsilon.device)

    directions = []
    for _ in range(2):
        epsilon = random_field(0.2)
        sigma = random_field(2e-3)
        if not edge_active:
            # Isolate the interior transpose without differentiating injection.
            for field in (epsilon, sigma):
                field[:2] = 0
                field[-2:] = 0
                field[:, :2] = 0
                field[:, -2:] = 0
                field[3, 3] = 0
        directions.append(tide.EMDirection(epsilon=epsilon, sigma=sigma))

    model = tide.EMModel(case.epsilon, case.sigma, case.mu)
    return case, model, directions


def _public_tm2d_operator(case, backend):
    if backend == "native" and not backend_utils.is_backend_available():
        pytest.skip("native backend not available")
    return tide.MaxwellTM(
        tide.Discretization(
            case.grid_spacing,
            case.dt,
            stencil=case.stencil,
            boundary=tide.CPML(case.pml_width),
            max_velocity=1.6e8,
        ),
        tide.Experiment(
            tide.Acquisition(case.source_location, case.receiver_location),
            case.source_amplitude,
        ),
        execution=tide.ExecutionOptions(backend=tide.BackendPreference(backend)),
        storage=tide.StorageOptions(compression=False),
        model_gradient_sampling_interval=1,
    )


def _perturb_public_model(model, direction, step):
    return tide.EMModel(
        model.epsilon + step * direction.epsilon,
        model.sigma + step * direction.sigma,
        model.mu,
    )


def _public_pairing(direction, gradient):
    return (direction.epsilon * gradient.epsilon).sum() + (
        direction.sigma * gradient.sigma
    ).sum()


_DERIVATIVE_BACKENDS = [
    pytest.param("native", "cpu", id="native_cpu"),
    pytest.param("native", "cuda", id="native_cuda"),
    pytest.param("reference", "cpu", id="reference_cpu"),
]


@pytest.mark.parametrize("backend,device", _DERIVATIVE_BACKENDS)
def test_public_tm2d_gauss_newton_is_symmetric(public_tm2d_derivative_case, backend):
    case, model, (u, v) = public_tm2d_derivative_case
    operator = _public_tm2d_operator(case, backend)
    objective = tide.workflow.ReceiverObjective(case.receiver_zeros())
    with operator.linearize(model) as linearized:
        hu = objective.hvp(linearized, u, mode="gauss_newton")
        hv = objective.hvp(linearized, v, mode="gauss_newton")
    lhs = _public_pairing(u, hv)
    rhs = _public_pairing(v, hu)
    scale = torch.maximum(lhs.abs(), rhs.abs())
    assert scale > 0
    assert float((lhs - rhs).abs() / scale) < 2e-8


@pytest.mark.parametrize("backend,device", _DERIVATIVE_BACKENDS)
@pytest.mark.parametrize("targets", [("epsilon",), ("epsilon", "sigma")])
def test_public_tm2d_hvp_batch_preserves_coupled_loss_and_targets(
    backend, device, targets,
):
    case, model, (u, v) = _make_public_tm2d_derivative_case(True, device)
    case = case.updated(
        source_amplitude=case.source_amplitude.repeat(2, 1, 1),
        source_location=case.source_location.repeat(2, 1, 1),
        receiver_location=case.receiver_location.repeat(2, 1, 1),
    )
    operator = _public_tm2d_operator(case, backend)

    def coupled_loss(predicted, observed):
        residual = predicted - observed
        # Couple original shots and adjacent time samples; mean reductions
        # must not acquire the extra direction axis.
        return (
            residual.mean(dim=1).square().mean()
            + 0.3 * (residual[1:] - residual[:-1]).square().mean()
        )

    observed = operator(model).receiver_data.detach() * 0.7
    objective = tide.workflow.ReceiverObjective(observed, loss=coupled_loss)
    direction = tide.EMDirection(
        epsilon=torch.stack((u.epsilon, v.epsilon, u.epsilon - v.epsilon)),
        sigma=torch.stack((u.sigma, v.sigma, u.sigma - v.sigma)),
    )
    with operator.linearize(model, targets=targets) as linearized:
        actual = objective.hvp_batch(linearized, direction, block_size=2)
        repeated = objective.hvp_batch(linearized, direction, block_size=1)
        expected = [
            objective.hvp(
                linearized,
                tide.EMDirection(
                    epsilon=direction.epsilon[index],
                    sigma=direction.sigma[index],
                ),
                mode="gauss_newton",
            )
            for index in range(3)
        ]
        if backend == "native" and device == "cuda":
            context = linearized._receiver_context
            assert context.background_builds == 1
            assert context.reused_directions == 5
            assert context.scattered_history_bytes == 0
    for name in targets:
        reference = torch.stack([getattr(item, name) for item in expected])
        _assert_relative_norm_close(getattr(actual, name), reference, rtol=2e-8)
        _assert_relative_norm_close(getattr(repeated, name), reference, rtol=2e-8)
    assert actual.mu is None
    if "sigma" not in targets:
        assert actual.sigma is None


@pytest.mark.parametrize("backend,device", _DERIVATIVE_BACKENDS)
def test_public_tm2d_second_vjp_matches_fixed_cotangent_vjp_fd(
    public_tm2d_derivative_case, backend
):
    case, model, (direction, _) = public_tm2d_derivative_case
    operator = _public_tm2d_operator(case, backend)
    reference = _public_tm2d_operator(case, "reference")
    generator = torch.Generator().manual_seed(41)
    cotangent = torch.randn(
        case.receiver_zeros().shape, generator=generator, dtype=torch.float64
    ).to(model.epsilon.device)
    with operator.linearize(model) as linearized:
        actual = linearized.second_vjp(direction, cotangent)

    # Keep the receiver cotangent fixed: this is D(J.T q)[v], not J.T J v.
    step = 1e-3
    gradients = []
    for signed_step in (step, -step):
        shifted = _perturb_public_model(model, direction, signed_step)
        with reference.linearize(shifted) as linearized:
            gradients.append(linearized.vjp(cotangent))
    for name in ("epsilon", "sigma"):
        expected = (getattr(gradients[0], name) - getattr(gradients[1], name)) / (
            2 * step
        )
        _assert_relative_norm_close(getattr(actual, name), expected, rtol=2e-5)


@pytest.mark.parametrize("backend,device", _DERIVATIVE_BACKENDS)
def test_public_tm2d_full_hvp_matches_nonzero_residual_gradient_fd(
    public_tm2d_derivative_case, backend
):
    case, model, (direction, _) = public_tm2d_derivative_case
    operator = _public_tm2d_operator(case, backend)
    reference = _public_tm2d_operator(case, "reference")
    predicted = reference(model).receiver_data.detach()
    objective = tide.workflow.ReceiverObjective(0.35 * predicted)
    with operator.linearize(model) as linearized:
        actual = objective.hvp(linearized, direction, mode="full")
        gauss_newton = objective.hvp(linearized, direction, mode="gauss_newton")

    step = 1e-3
    gradients = []
    for signed_step in (step, -step):
        shifted = _perturb_public_model(model, direction, signed_step)
        with reference.linearize(shifted) as linearized:
            gradients.append(objective.gradient(linearized))
    correction_norm = 0.0
    full_norm = 0.0
    for name in ("epsilon", "sigma"):
        expected = (getattr(gradients[0], name) - getattr(gradients[1], name)) / (
            2 * step
        )
        part = getattr(actual, name)
        _assert_relative_norm_close(part, expected, rtol=2e-5)
        correction_norm += (part - getattr(gauss_newton, name)).square().sum()
        full_norm += part.square().sum()
    # A zero-residual comparison would let a missing second-order term pass.
    assert float(correction_norm / full_norm) > 1e-6


def _tm2d_native_example_on(device: torch.device) -> MaxwellExample:
    return _build_tm2d_native_example(device)


@pytest.mark.skipif(
    not backend_utils.is_backend_available(), reason="native backend not available"
)
def test_tm2d_receiver_hvp_native_does_not_run_a_separate_forward(monkeypatch):
    case = _tm2d_native_example_on(torch.device("cpu"))
    forward_module = importlib.import_module("tide.maxwell.tm2d")
    monkeypatch.setattr(
        forward_module,
        "maxwelltm",
        _fail_if_separate_forward_is_called,
    )

    result = tm2d_receiver_hvp_native(
        case.epsilon,
        case.sigma,
        case.mu,
        vepsilon=case.vepsilon,
        vsigma=case.vsigma,
        grid_spacing=case.grid_spacing,
        dt=case.dt,
        source_amplitude=case.source_amplitude,
        source_location=case.source_location,
        receiver_location=case.receiver_location,
        observed_data=case.observed_data,
        misfit_fn=_nonlinear_receiver_misfit,
        pml_width=0,
        stencil=2,
    )

    _assert_finite_nonzero_hvp(*result)


@pytest.mark.skipif(
    not backend_utils.is_backend_available(), reason="native backend not available"
)
def test_maxwell3d_native_backward_rejects_nested_autodiff():
    example = make_maxwell3d_example(
        shape=(5, 6, 7),
        nt=8,
        grid_spacing=(0.03, 0.02, 0.02),
        dt=4e-11,
        frequency=80e6,
        dtype=torch.float64,
        sigma=3e-4,
        source_location=(2, 2, 1),
        receiver_locations=((2, 2, 4),),
        pml_width=2,
        stencil=2,
    )
    epsilon = example.epsilon.clone().requires_grad_(True)
    predicted = example.run(epsilon=epsilon, python_backend=False)[-1]
    with pytest.raises(RuntimeError, match="maxwell3d_hvp"):
        torch.autograd.grad(
            predicted.square().sum(),
            epsilon,
            create_graph=True,
        )


def test_maxwell3d_receiver_hvp_naive_matches_exact_nested_autodiff():
    example = make_maxwell3d_example(
        shape=(5, 6, 7),
        nt=8,
        grid_spacing=(0.03, 0.02, 0.02),
        dt=4e-11,
        frequency=80e6,
        dtype=torch.float64,
        sigma=3e-4,
        source_location=(2, 2, 1),
        receiver_locations=((2, 2, 4), (2, 2, 5)),
        pml_width=2,
        stencil=2,
    )
    epsilon = example.epsilon.clone()
    epsilon[1:3, 3, 3] = 4.25
    example = example.updated(epsilon=epsilon)
    observed_data = example.receiver_zeros()

    torch.manual_seed(1)
    vepsilon = 0.03 * torch.randn_like(example.epsilon)
    vepsilon = vepsilon / vepsilon.abs().amax()
    vsigma = 0.02 * torch.randn_like(example.sigma)
    vsigma = vsigma / vsigma.abs().amax()

    exact = _exact_hvp(
        example,
        vepsilon=vepsilon,
        vsigma=vsigma,
        observed_data=observed_data,
    )
    actual = maxwell3d_receiver_hvp_naive(
        example.epsilon,
        example.sigma,
        example.mu,
        vepsilon=vepsilon,
        vsigma=vsigma,
        grid_spacing=example.grid_spacing,
        dt=example.dt,
        source_amplitude=example.source_amplitude,
        source_location=example.source_location,
        receiver_location=example.receiver_location,
        observed_data=observed_data,
        misfit_fn=_nonlinear_receiver_misfit,
        pml_width=example.pml_width,
        stencil=example.stencil,
        source_component=example.source_component,
        receiver_component=example.receiver_component,
    )

    for actual_part, exact_part in zip(actual, exact, strict=True):
        _assert_relative_norm_close(actual_part, exact_part, rtol=1e-6)


def test_maxwell3d_receiver_hvp_naive_does_not_run_a_separate_forward(monkeypatch):
    dtype = torch.float64
    nz, ny, nx = 5, 6, 7
    nt = 8
    dt = 4e-11
    epsilon = torch.full((nz, ny, nx), 4.0, dtype=dtype)
    sigma = torch.full_like(epsilon, 3e-4)
    mu = torch.ones_like(epsilon)
    source_location = torch.tensor([[[2, 2, 1]]], dtype=torch.long)
    receiver_location = torch.tensor([[[2, 2, 4]]], dtype=torch.long)
    source_amplitude = tide.ricker(
        80e6, nt, dt, peak_time=1.0 / 80e6, dtype=dtype
    ).view(1, 1, nt)
    forward_module = importlib.import_module("tide.maxwell.maxwell3d")
    monkeypatch.setattr(
        forward_module,
        "maxwell3d",
        _fail_if_separate_forward_is_called,
    )

    result = maxwell3d_receiver_hvp_naive(
        epsilon,
        sigma,
        mu,
        vepsilon=torch.full_like(epsilon, 0.01),
        vsigma=torch.full_like(sigma, 0.01),
        grid_spacing=(0.03, 0.02, 0.02),
        dt=dt,
        source_amplitude=source_amplitude,
        source_location=source_location,
        receiver_location=receiver_location,
        observed_data=torch.zeros(nt, 1, 1, dtype=dtype),
        misfit_fn=_nonlinear_receiver_misfit,
        pml_width=2,
        stencil=2,
        source_component="ey",
        receiver_component="ey",
    )

    _assert_finite_nonzero_hvp(*result)


@pytest.mark.skipif(
    not backend_utils.is_backend_available(), reason="native backend not available"
)
def test_maxwell3d_receiver_hvp_native_does_not_run_a_separate_forward(monkeypatch):
    dtype = torch.float64
    nz, ny, nx = 5, 6, 7
    nt = 8
    dt = 4e-11
    epsilon = torch.full((nz, ny, nx), 4.0, dtype=dtype)
    sigma = torch.full_like(epsilon, 3e-4)
    mu = torch.ones_like(epsilon)
    source_location = torch.tensor([[[2, 2, 1]]], dtype=torch.long)
    receiver_location = torch.tensor([[[2, 2, 4]]], dtype=torch.long)
    source_amplitude = tide.ricker(
        80e6, nt, dt, peak_time=1.0 / 80e6, dtype=dtype
    ).view(1, 1, nt)
    forward_module = importlib.import_module("tide.maxwell.maxwell3d")
    monkeypatch.setattr(
        forward_module,
        "maxwell3d",
        _fail_if_separate_forward_is_called,
    )

    result = maxwell3d_receiver_hvp_native(
        epsilon,
        sigma,
        mu,
        vepsilon=torch.full_like(epsilon, 0.01),
        vsigma=torch.full_like(sigma, 0.01),
        grid_spacing=(0.03, 0.02, 0.02),
        dt=dt,
        source_amplitude=source_amplitude,
        source_location=source_location,
        receiver_location=receiver_location,
        observed_data=torch.zeros(nt, 1, 1, dtype=dtype),
        misfit_fn=_nonlinear_receiver_misfit,
        pml_width=2,
        stencil=2,
        source_component="ey",
        receiver_component="ey",
    )

    _assert_finite_nonzero_hvp(*result)


@pytest.mark.skipif(
    not backend_utils.is_backend_available() or not torch.cuda.is_available(),
    reason="native cuda backend not available",
)
def test_maxwell3d_receiver_hvp_native_cuda_returns_coeff_hvp():
    device = torch.device("cuda")
    dtype = torch.float32
    nz, ny, nx = 5, 6, 7
    nt = 8
    dt = 4e-11

    epsilon = torch.full((nz, ny, nx), 4.0, device=device, dtype=dtype)
    epsilon[nz // 2 - 1 : nz // 2 + 1, ny // 2, nx // 2] = 4.25
    sigma = torch.full((nz, ny, nx), 3e-4, device=device, dtype=dtype)
    mu = torch.ones_like(epsilon)

    source_location = torch.tensor([[[2, 2, 1]]], dtype=torch.long, device=device)
    receiver_location = torch.tensor(
        [[[2, 2, 4], [2, 2, 5]]],
        dtype=torch.long,
        device=device,
    )
    source_amplitude = tide.ricker(
        80e6,
        nt,
        dt,
        peak_time=1.0 / 80e6,
        dtype=dtype,
        device=device,
    ).view(1, 1, nt)
    observed_data = torch.zeros(
        nt, 1, receiver_location.shape[1], device=device, dtype=dtype
    )

    torch.manual_seed(11)
    vepsilon = 0.03 * torch.randn_like(epsilon)
    vepsilon = vepsilon / vepsilon.abs().amax()
    vsigma = 0.02 * torch.randn_like(sigma)
    vsigma = vsigma / vsigma.abs().amax()

    hvp_epsilon_native, hvp_sigma_native = maxwell3d_receiver_hvp_native(
        epsilon,
        sigma,
        mu,
        vepsilon=vepsilon,
        vsigma=vsigma,
        grid_spacing=(0.03, 0.02, 0.02),
        dt=dt,
        source_amplitude=source_amplitude,
        source_location=source_location,
        receiver_location=receiver_location,
        observed_data=observed_data,
        misfit_fn=_nonlinear_receiver_misfit,
        pml_width=2,
        stencil=2,
        source_component="ey",
        receiver_component="ey",
    )

    _assert_finite_nonzero_hvp(hvp_epsilon_native, hvp_sigma_native)


@pytest.fixture(
    params=[("ex", "ey", 0), ("ex", "ey", 2), ("ez", "ex", 2)],
    ids=["interior_ex_ey", "pml_ex_ey", "pml_ez_ex"],
)
def public_maxwell3d_derivative_case(request, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required for FP64 derivative regressions")
    source_component, receiver_component, pml_width = request.param
    case = make_maxwell3d_example(
        shape=(5, 6, 7),
        nt=64,
        grid_spacing=(0.03, 0.02, 0.02),
        dt=4e-11,
        frequency=600e6,
        peak_time=8 * 4e-11,
        dtype=torch.float64,
        device=device,
        sigma=5e-3,
        source_location=(2, 2, 2),
        receiver_locations=(
            (0, 2, 3),
            (4, 3, 2),
            (2, 0, 3),
            (3, 5, 2),
            (2, 3, 0),
            (3, 2, 6),
            (2, 3, 4),
        ),
        pml_width=pml_width,
        stencil=2,
        source_component=source_component,
        receiver_component=receiver_component,
    )
    generator = torch.Generator().manual_seed(2027)

    def random_field(scale):
        return scale * torch.randn(
            case.epsilon.shape, generator=generator, dtype=torch.float64
        ).to(case.epsilon.device)

    case = case.updated(
        epsilon=case.epsilon + random_field(0.15),
        sigma=case.sigma + random_field(4e-4),
    )
    # Leave all six model faces active: their extension into CPML is differentiated.
    directions = [
        tide.EMDirection(epsilon=random_field(0.2), sigma=random_field(2e-3))
        for _ in range(2)
    ]
    if not pml_width:
        for direction in directions:
            for field in (direction.epsilon, direction.sigma):
                field[:2] = 0
                field[-2:] = 0
                field[:, :2] = 0
                field[:, -2:] = 0
                field[:, :, :2] = 0
                field[:, :, -2:] = 0
                field[2, 2, 2] = 0
    return case, tide.EMModel(case.epsilon, case.sigma, case.mu), directions


def _public_maxwell3d_operator(case, backend):
    if backend == "native" and not backend_utils.is_backend_available():
        pytest.skip("native backend not available")
    return tide.Maxwell3D(
        tide.Discretization(
            case.grid_spacing,
            case.dt,
            stencil=case.stencil,
            boundary=tide.CPML(case.pml_width),
            max_velocity=1.6e8,
        ),
        tide.Experiment(
            tide.Acquisition(case.source_location, case.receiver_location),
            case.source_amplitude,
            source_component=case.source_component,
            receiver_component=case.receiver_component,
        ),
        execution=tide.ExecutionOptions(backend=tide.BackendPreference(backend)),
        storage=tide.StorageOptions(compression=False),
        model_gradient_sampling_interval=1,
    )


def _filtered_receiver_quadratic(predicted, observed):
    residual = predicted - observed
    filtered = residual[1:] + 0.4 * residual[:-1]
    return 0.5 * filtered.square().sum()


@pytest.mark.parametrize("backend,device", _DERIVATIVE_BACKENDS)
def test_public_maxwell3d_jvp_matches_forward_fd(
    public_maxwell3d_derivative_case, backend
):
    case, model, (direction, _) = public_maxwell3d_derivative_case
    operator = _public_maxwell3d_operator(case, backend)
    reference = _public_maxwell3d_operator(case, "reference")
    step = 1e-3
    # Separate physical directions prevent a conductivity error from being
    # masked by permittivity, and vice versa.
    for name in ("epsilon", "sigma"):
        isolated = tide.EMDirection(
            epsilon=(
                direction.epsilon
                if name == "epsilon"
                else torch.zeros_like(model.epsilon)
            ),
            sigma=(
                direction.sigma if name == "sigma" else torch.zeros_like(model.sigma)
            ),
        )
        with operator.linearize(model) as linearized:
            actual = linearized.jvp(isolated).receiver_data
        with torch.no_grad():
            plus = reference(_perturb_public_model(model, isolated, step)).receiver_data
            minus = reference(
                _perturb_public_model(model, isolated, -step)
            ).receiver_data
        # Ordinary forward differences do not share the Born padding path.
        _assert_relative_norm_close(actual, (plus - minus) / (2 * step), rtol=2e-5)


@pytest.mark.parametrize("backend,device", _DERIVATIVE_BACKENDS)
def test_public_maxwell3d_gauss_newton_is_symmetric_after_jvp(
    public_maxwell3d_derivative_case, backend
):
    case, model, (u, v) = public_maxwell3d_derivative_case
    operator = _public_maxwell3d_operator(case, backend)
    objective = tide.workflow.ReceiverObjective(
        case.receiver_zeros(), loss=_filtered_receiver_quadratic
    )
    with operator.linearize(model) as linearized:
        # The Born pass installs the primal used by the following native VJP.
        linearized.jvp(u)
        hu = objective.hvp(linearized, u, mode="gauss_newton")
        hv = objective.hvp(linearized, v, mode="gauss_newton")
    lhs = _public_pairing(u, hv)
    rhs = _public_pairing(v, hu)
    scale = torch.maximum(lhs.abs(), rhs.abs())
    assert scale > 0
    assert float((lhs - rhs).abs() / scale) < 2e-8


@pytest.mark.parametrize("backend,device", _DERIVATIVE_BACKENDS)
def test_public_maxwell3d_second_vjp_matches_fixed_cotangent_vjp_fd(
    public_maxwell3d_derivative_case, backend
):
    case, model, (direction, _) = public_maxwell3d_derivative_case
    operator = _public_maxwell3d_operator(case, backend)
    reference = _public_maxwell3d_operator(case, "reference")
    generator = torch.Generator().manual_seed(42)
    cotangent = torch.randn(
        case.receiver_zeros().shape, generator=generator, dtype=torch.float64
    ).to(model.epsilon.device)
    with operator.linearize(model) as linearized:
        actual = linearized.second_vjp(direction, cotangent)

    # Hold q fixed while differentiating the ordinary forward adjoint J.T q.
    step = 1e-3
    gradients = []
    for signed_step in (step, -step):
        shifted = _perturb_public_model(model, direction, signed_step)
        with reference.linearize(shifted) as linearized:
            gradients.append(linearized.vjp(cotangent))
    for name in ("epsilon", "sigma"):
        expected = (getattr(gradients[0], name) - getattr(gradients[1], name)) / (
            2 * step
        )
        _assert_relative_norm_close(getattr(actual, name), expected, rtol=2e-5)


@pytest.mark.parametrize("backend,device", _DERIVATIVE_BACKENDS)
def test_public_maxwell3d_full_hvp_matches_filtered_gradient_fd(
    public_maxwell3d_derivative_case, backend
):
    case, model, (direction, _) = public_maxwell3d_derivative_case
    operator = _public_maxwell3d_operator(case, backend)
    reference = _public_maxwell3d_operator(case, "reference")
    predicted = reference(model).receiver_data.detach()
    objective = tide.workflow.ReceiverObjective(
        0.97 * predicted, loss=_filtered_receiver_quadratic
    )
    with operator.linearize(model) as linearized:
        linearized.jvp(direction)
        actual = objective.hvp(linearized, direction, mode="full")
        gauss_newton = objective.hvp(linearized, direction, mode="gauss_newton")

    step = 1e-3
    gradients = []
    for signed_step in (step, -step):
        shifted = _perturb_public_model(model, direction, signed_step)
        with reference.linearize(shifted) as linearized:
            gradients.append(objective.gradient(linearized))
    correction_norm = 0.0
    full_norm = 0.0
    for name in ("epsilon", "sigma"):
        expected = (getattr(gradients[0], name) - getattr(gradients[1], name)) / (
            2 * step
        )
        part = getattr(actual, name)
        _assert_relative_norm_close(part, expected, rtol=2e-5)
        correction_norm += (part - getattr(gauss_newton, name)).square().sum()
        full_norm += part.square().sum()
    assert float(correction_norm / full_norm) > 1e-8


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_maxwell3d_native_born_mixed_receiver_vjp_is_additive(
    public_maxwell3d_derivative_case,
):
    case, model, (direction, _) = public_maxwell3d_derivative_case
    if not backend_utils.is_backend_available():
        pytest.skip("native backend not available")
    epsilon = model.epsilon.detach().requires_grad_(True)
    sigma = model.sigma.detach().requires_grad_(True)
    result = case.run_born(
        epsilon=epsilon,
        sigma=sigma,
        depsilon=direction.epsilon,
        dsigma=direction.sigma,
        bg_receiver_location=case.receiver_location,
        max_vel=1.6e8,
        python_backend=False,
        storage_compression=False,
        model_gradient_sampling_interval=1,
        linearize_source=True,
    )
    background, tangent = result[-2:]
    generator = torch.Generator().manual_seed(43)
    cotangents = [
        torch.randn(trace.shape, generator=generator, dtype=torch.float64).to(
            trace.device
        )
        / trace.detach().norm()
        for trace in (background, tangent)
    ]
    background_loss = (background * cotangents[0]).sum()
    tangent_loss = (tangent * cotangents[1]).sum()
    parameters = (epsilon, sigma)
    background_gradient = torch.autograd.grad(
        background_loss, parameters, retain_graph=True
    )
    tangent_gradient = torch.autograd.grad(tangent_loss, parameters, retain_graph=True)
    mixed_gradient = torch.autograd.grad(background_loss + tangent_loss, parameters)
    for background_part, tangent_part, mixed_part in zip(
        background_gradient, tangent_gradient, mixed_gradient, strict=True
    ):
        assert background_part.norm() > 0
        assert tangent_part.norm() > 0
        _assert_relative_norm_close(
            mixed_part, background_part + tangent_part, rtol=2e-10
        )
