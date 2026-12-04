import numpy as np

from efcfa_amm.calibration import NestedOUCalibrator
from efcfa_amm.dynamics import NestedOUParams, NestedOUSimulator
from efcfa_amm.kalman import NestedOUFilter


def test_mle_recovers_true_parameters_from_observed_series() -> None:
    """Test de vérité asymptotique : retrouve (kappa, eta, sigma, nu) sans voir U_t."""
    true_params = NestedOUParams(kappa=120.0, eta=7.5, sigma=0.04, nu=0.01, rho=0.0)
    dt = 1.0 / 365.0   # Pas journalier (kappa*dt ~ 0.33, eta*dt ~ 0.02)
    n_steps = 40_000   # ~820 cycles lents : écart-type CRLB < 3% sur kappa, < 10% sur eta/nu

    sim = NestedOUSimulator(true_params)
    S_paths, _ = sim.simulate(dt=dt, n_steps=n_steps, n_paths=1, seed=77)
    observed_s = S_paths[0]

    true_filter_res = NestedOUFilter(true_params, dt).filter(observed_s)

    calibrator = NestedOUCalibrator(dt=dt)
    result = calibrator.fit(observed_s)
    est = result.params

    # 1. L'optimiseur doit atteindre au moins la vraisemblance des vrais paramètres
    assert result.log_likelihood >= true_filter_res.log_likelihood - 1e-4

    # 2. Précision sur les 4 paramètres identifiables (marge > 3 sigma CRLB)
    assert np.isclose(est.kappa, true_params.kappa, rtol=0.12)
    assert np.isclose(est.eta, true_params.eta, rtol=0.25)
    assert np.isclose(est.sigma, true_params.sigma, rtol=0.04)
    assert np.isclose(est.nu, true_params.nu, rtol=0.20)

    # 3. Le filtre calibré reconstruit la même trajectoire U_hat que le filtre oracle
    est_filter_res = NestedOUFilter(est, dt).filter(observed_s)
    corr_u_hat = np.corrcoef(true_filter_res.u_hat, est_filter_res.u_hat)[0, 1]
    assert corr_u_hat > 0.995


def test_mle_distinguishes_calm_peg_from_stressed_peg() -> None:
    """Vérifie que le calibreur sépare un régime calme (nu faible) d'un régime tendu (nu élevé)."""
    dt = 1.0 / (365.0 * 24.0)
    n_steps = 17_520

    calm_params = NestedOUParams(kappa=50.0, eta=4.0, sigma=0.02, nu=0.004)
    stressed_params = NestedOUParams(kappa=50.0, eta=4.0, sigma=0.02, nu=0.025)

    s_calm = NestedOUSimulator(calm_params).simulate(dt=dt, n_steps=n_steps, n_paths=1, seed=10)[0][0]
    s_stressed = NestedOUSimulator(stressed_params).simulate(dt=dt, n_steps=n_steps, n_paths=1, seed=10)[0][0]

    cal = NestedOUCalibrator(dt=dt)
    res_calm = cal.fit(s_calm)
    res_stressed = cal.fit(s_stressed)

    assert res_stressed.params.nu > 3.0 * res_calm.params.nu
    assert np.isclose(res_calm.params.sigma, res_stressed.params.sigma, rtol=0.05)