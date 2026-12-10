import numpy as np
from scipy import stats

from efcfa_amm.dynamics import NestedOUParams, NestedOUSimulator
from efcfa_amm.kalman import NestedOUFilter


def test_kalman_innovations_are_standard_white_noise() -> None:
    """Vérifie que les innovations normalisées e_k / sqrt(F_k) suivent N(0, 1) sans autocorrélation."""
    params = NestedOUParams(kappa=60.0, eta=3.0, sigma=0.025, nu=0.015, rho=-0.15)
    dt = 1.0 / (365.0 * 24.0)

    sim = NestedOUSimulator(params)
    S_paths, _ = sim.simulate(dt=dt, n_steps=15_000, n_paths=1, seed=101)
    s_series = S_paths[0]

    kf = NestedOUFilter(params, dt)
    res = kf.filter(s_series)

    z = res.innovations / np.sqrt(res.innovation_vars)

    # Moyenne ~ 0, variance ~ 1
    assert np.isclose(np.mean(z), 0.0, atol=0.03)
    assert np.isclose(np.var(z), 1.0, rtol=0.04)

    # Test de normalité de Kolmogorov-Smirnov (p-value > 0.05)
    _, p_value = stats.kstest(z, "norm")
    assert p_value > 0.05

    # Absence d'autocorrélation au lag 1 (propriété d'orthogonalité des innovations)
    lag1_corr = np.corrcoef(z[:-1], z[1:])[0, 1]
    assert abs(lag1_corr) < 0.03


def test_kalman_beats_naive_estimators_on_mse() -> None:
    """Vérifie que U_hat estime U_true mieux que U=0 (parité fixe) et mieux que S_t (prix brut)."""
    params = NestedOUParams(kappa=50.0, eta=2.0, sigma=0.03, nu=0.015)
    dt = 1.0 / (365.0 * 24.0)

    sim = NestedOUSimulator(params)
    S_paths, U_paths = sim.simulate(dt=dt, n_steps=10_000, n_paths=1, seed=202)
    s_series = S_paths[0]
    u_true = U_paths[0]

    kf = NestedOUFilter(params, dt)
    res = kf.filter(s_series)

    mse_kalman = np.mean((res.u_hat - u_true) ** 2)
    mse_fixed_peg = np.mean((0.0 - u_true) ** 2)
    mse_raw_price = np.mean((s_series - u_true) ** 2)

    assert mse_kalman < mse_fixed_peg
    assert mse_kalman < mse_raw_price


def test_kalman_posterior_variance_matches_empirical_error() -> None:
    """Vérifie sur Monte-Carlo que P_T est la vraie variance conditionnelle de (U_T - U_hat_T)."""
    params = NestedOUParams(kappa=45.0, eta=3.0, sigma=0.02, nu=0.012, rho=0.2)
    dt = 1.0 / 365.0
    n_steps = 120
    n_paths = 5_000

    sim = NestedOUSimulator(params)
    S_paths, U_paths = sim.simulate(dt=dt, n_steps=n_steps, n_paths=n_paths, seed=303)

    kf = NestedOUFilter(params, dt)
    errors_T = np.empty(n_paths)
    p_T_reported = 0.0

    for i in range(n_paths):
        res = kf.filter(S_paths[i])
        errors_T[i] = U_paths[i, -1] - res.u_hat[-1]
        p_T_reported = res.p_var[-1]

    assert np.isclose(np.mean(errors_T), 0.0, atol=2e-4)
    assert np.isclose(np.var(errors_T), p_T_reported, rtol=0.04)


def test_kalman_batch_equals_streaming_step() -> None:
    """Vérifie l'identité exacte entre filter() en bloc et step() tick par tick."""
    params = NestedOUParams(kappa=55.0, eta=2.5, sigma=0.02, nu=0.01, rho=-0.1)
    dt = 1.0 / (365.0 * 24.0)

    sim = NestedOUSimulator(params)
    S_paths, _ = sim.simulate(dt=dt, n_steps=200, n_paths=1, seed=404)
    s_series = S_paths[0]

    kf = NestedOUFilter(params, dt)
    batch_res = kf.filter(s_series, init_stationary=True)

    u0, p0 = kf.reset(s_series[0], init_stationary=True)
    u_stream = [u0]
    p_stream = [p0]
    for s_next in s_series[1:]:
        u_next, p_next, _, _, _ = kf.step(s_next)
        u_stream.append(u_next)
        p_stream.append(p_next)

    assert np.allclose(batch_res.u_hat, np.array(u_stream), rtol=1e-13, atol=1e-15)
    assert np.allclose(batch_res.p_var, np.array(p_stream), rtol=1e-13, atol=1e-15)


def test_kalman_rigid_peg_degenerate_case() -> None:
    """Lorsque nu = 0, la cible cachée vaut 0 et le filtre maintient U_hat = 0, P = 0."""
    params = NestedOUParams(kappa=50.0, eta=2.0, sigma=0.02, nu=0.0)
    dt = 1.0 / 365.0

    sim = NestedOUSimulator(params)
    S_paths, _ = sim.simulate(dt=dt, n_steps=100, n_paths=1, seed=505)

    kf = NestedOUFilter(params, dt)
    res = kf.filter(S_paths[0])

    assert np.all(res.u_hat == 0.0)
    assert np.all(res.p_var == 0.0)
    assert np.all(res.gains == 0.0)

def test_kalman_small_updates_do_not_freeze_covariance() -> None:
    params = NestedOUParams(kappa=2.0, eta=1.0, sigma=0.02, nu=1e-7)
    kf = NestedOUFilter(params, dt=0.01)
    s = np.zeros(200)
    batch = kf.filter(s, init_stationary=False)
    kf.reset(s[0], init_stationary=False)
    streaming = np.array([kf.step(obs)[1] for obs in s[1:]])

    assert batch.p_var[-1] > 10 * batch.p_var[1]
    np.testing.assert_allclose(batch.p_var[1:], streaming, rtol=1e-14, atol=0)
