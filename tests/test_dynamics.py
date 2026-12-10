import numpy as np
import pytest

from efcfa_amm.dynamics import NestedOUParams, NestedOUSimulator


def test_parameter_validation() -> None:
    """Vérifie que les contraintes d'identifiabilité et de positivité sont appliquées."""
    with pytest.raises(ValueError, match="kappa"):
        NestedOUParams(kappa=5.0, eta=10.0, sigma=0.02, nu=0.01)

    with pytest.raises(ValueError, match="eta"):
        NestedOUParams(kappa=10.0, eta=0.0, sigma=0.02, nu=0.01)

    with pytest.raises(ValueError, match="rho"):
        NestedOUParams(kappa=10.0, eta=2.0, sigma=0.02, nu=0.01, rho=1.0)


def test_rate_normalization_roundtrip() -> None:
    """Vérifie la conversion entre taux brut FCFA et écart relatif."""
    params = NestedOUParams(kappa=50.0, eta=2.0, sigma=0.02, nu=0.01, peg_rate=655.957)
    s_sample = np.array([-0.02, 0.0, 0.015])
    raw = params.to_raw_rate(s_sample)

    assert np.isclose(raw[1], 655.957)
    assert np.allclose(params.to_relative_deviation(raw), s_sample)


def test_exact_discretization_lyapunov_identity() -> None:
    """Vérifie que A_d et Q_d préservent exactement la covariance stationnaire Q_inf."""
    params = NestedOUParams(kappa=60.0, eta=3.0, sigma=0.025, nu=0.012, rho=-0.2)
    sim = NestedOUSimulator(params)

    dt = 1.0 / (365.0 * 24.0)  # Pas horaire
    A_d, Q_d = sim.discretize(dt)
    Q_inf = params.stationary_covariance()

    # Formule analytique de A_d
    exp_k = np.exp(-params.kappa * dt)
    exp_e = np.exp(-params.eta * dt)
    expected_A_d = np.array(
        [
            [exp_k, (params.kappa / (params.kappa - params.eta)) * (exp_e - exp_k)],
            [0.0, exp_e],
        ]
    )
    assert np.allclose(A_d, expected_A_d, rtol=1e-12)

    # Identité de Lyapunov discrète : Q_inf = A_d @ Q_inf @ A_d.T + Q_d
    reconstructed_Q_inf = A_d @ Q_inf @ A_d.T + Q_d
    assert np.allclose(reconstructed_Q_inf, Q_inf, rtol=1e-12)


def test_stationary_moments_convergence() -> None:
    """Test Monte-Carlo : convergence vers les moments stationnaires théoriques."""
    params = NestedOUParams(kappa=40.0, eta=4.0, sigma=0.03, nu=0.015, rho=0.0)
    sim = NestedOUSimulator(params)

    # Horizon T = 2.0 ans suffisant pour atteindre le régime stationnaire (exp(-4 * 2) ~ 3e-4)
    dt = 0.01
    n_steps = 200
    n_paths = 30_000

    S_paths, U_paths = sim.simulate(dt=dt, n_steps=n_steps, n_paths=n_paths, seed=42)

    S_T = S_paths[:, -1]
    U_T = U_paths[:, -1]

    # Formules fermées théoriques pour rho = 0
    var_U_theo = (params.nu**2) / (2.0 * params.eta)
    cov_SU_theo = (params.kappa / (params.kappa + params.eta)) * var_U_theo
    var_S_theo = (params.sigma**2) / (2.0 * params.kappa) + cov_SU_theo

    Q_inf = params.stationary_covariance()
    assert np.isclose(Q_inf[0, 0], var_S_theo, rtol=1e-12)
    assert np.isclose(Q_inf[1, 1], var_U_theo, rtol=1e-12)
    assert np.isclose(Q_inf[0, 1], cov_SU_theo, rtol=1e-12)

    # Comparaison avec les moments empiriques (tolérance 2 % sur 30 000 trajectoires)
    empirical_cov = np.cov(np.vstack([S_T, U_T]))
    assert np.isclose(np.mean(S_T), 0.0, atol=5e-4)
    assert np.isclose(np.mean(U_T), 0.0, atol=5e-4)
    assert np.isclose(empirical_cov[0, 0], var_S_theo, rtol=0.02)
    assert np.isclose(empirical_cov[1, 1], var_U_theo, rtol=0.02)
    assert np.isclose(empirical_cov[0, 1], cov_SU_theo, rtol=0.025)


def test_rigid_peg_degenerate_case() -> None:
    """Vérifie le cas limite nu = 0 (parité rigide : U_t reste bloqué à 0)."""
    params = NestedOUParams(kappa=50.0, eta=2.0, sigma=0.02, nu=0.0)
    sim = NestedOUSimulator(params)

    S_paths, U_paths = sim.simulate(dt=1 / 365, n_steps=100, n_paths=50, z0=(0.005, 0.0), seed=7)
    assert np.all(U_paths == 0.0)
    assert np.std(S_paths[:, -1]) > 0.0

def test_coarse_step_preserves_stationary_covariance() -> None:
    params = NestedOUParams(kappa=1_000.0, eta=0.8, sigma=0.025, nu=0.012, rho=-0.2)
    transition, covariance = NestedOUSimulator(params).discretize(1.0)
    stationary = params.stationary_covariance()

    assert transition[1, 1] == pytest.approx(np.exp(-params.eta))
    assert np.all(np.linalg.eigvalsh(covariance) >= 0.0)
    np.testing.assert_allclose(
        transition @ stationary @ transition.T + covariance, stationary, rtol=1e-11, atol=0,
    )


def test_coarse_step_resolves_slow_mode_with_very_fast_mean_reversion() -> None:
    params = NestedOUParams(kappa=1e20, eta=0.8, sigma=0.025, nu=0.012)
    transition, covariance = NestedOUSimulator(params).discretize(1.0)
    slow_variance = params.nu**2 * -np.expm1(-2 * params.eta) / (2 * params.eta)

    assert transition[1, 1] == pytest.approx(np.exp(-params.eta), rel=1e-12)
    assert covariance[1, 1] == pytest.approx(slow_variance, rel=1e-12)
    assert np.all(np.isfinite(covariance))


@pytest.mark.parametrize("dt", [np.nan, np.inf])
def test_discretize_rejects_nonfinite_steps(dt) -> None:
    sim = NestedOUSimulator(NestedOUParams(kappa=50.0, eta=2.0, sigma=0.02, nu=0.01))
    with pytest.raises(ValueError, match="dt must be finite"):
        sim.discretize(dt)
