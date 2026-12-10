import numpy as np
import pytest

from efcfa_amm.backtest import AMMBacktester
from efcfa_amm.dynamics import NestedOUParams
from efcfa_amm.quoting_policy import OptimalQuotingPolicy, QuotingParams


def _build_policy() -> OptimalQuotingPolicy:
    dyn = NestedOUParams(kappa=60.0, eta=4.0, sigma=0.03, nu=0.01, rho=0.0)
    qp = QuotingParams(
        gamma=5.0,
        arrival_rate=2_000.0,
        kappa_intensity=800.0,
        trade_size=1.0,
        max_inventory=15.0,
    )
    return OptimalQuotingPolicy(dyn, qp)


def test_backtest_accounting_identity_and_inventory_bounds() -> None:
    """Vérifie l'identité comptable W_t = X_t + q_t * S_t et le respect strict de [-Q_max, Q_max]."""
    policy = _build_policy()
    backtester = AMMBacktester(policy)
    dt = 1.0 / 1_460.0

    # Trajectoire déterministe sinusoïdale autour du peg
    t_grid = np.linspace(0.0, 0.5, 400)
    s_series = 0.008 * np.sin(20.0 * t_grid)

    results = backtester.compare_on_series(s_series=s_series, dt=dt, seed=123)
    for name, res in results.items():
        # Identité Mark-to-Market exacte à chaque pas
        expected_wealth = res.cash_path + res.inventory_path * s_series
        assert np.allclose(res.wealth_path, expected_wealth, atol=1e-12), name

        # Inventaire strictement borné par max_inventory
        assert res.max_abs_inventory <= policy.qp.max_inventory + 1e-12, name

        # Cohérence XOF et drawdown
        assert np.isclose(res.final_pnl_xof, res.final_pnl * policy.dynamics.peg_rate)
        assert res.max_drawdown >= 0.0
        assert res.n_trades == res.n_buys + res.n_sells


def test_backtest_reproducibility_with_fixed_seed() -> None:
    """Vérifie qu'une même graine produit exactement les mêmes résultats."""
    policy = _build_policy()
    backtester = AMMBacktester(policy)
    dt = 1.0 / 1_460.0
    s_series = np.linspace(-0.004, 0.004, 250)

    r1 = backtester.run_on_series(s_series, dt=dt, strategy="kalman_ou", seed=99)
    r2 = backtester.run_on_series(s_series, dt=dt, strategy="kalman_ou", seed=99)

    assert np.array_equal(r1.wealth_path, r2.wealth_path)
    assert np.array_equal(r1.inventory_path, r2.inventory_path)
    assert r1.n_buys == r2.n_buys and r1.n_sells == r2.n_sells


def test_monte_carlo_kalman_ou_outperforms_benchmarks() -> None:
    """Vérifie que kalman_ou domine naive_as et fixed_spread en Monte-Carlo apparié."""
    policy = _build_policy()
    backtester = AMMBacktester(policy)

    comp = backtester.run_monte_carlo(
        dt=1.0 / 1_460.0,
        n_steps=730,     # 6 mois à pas de 6 heures
        n_paths=50,
        seed=42,
    )

    s_opt = comp.summaries["kalman_ou"]
    s_as = comp.summaries["naive_as"]
    s_fix = comp.summaries["fixed_spread"]

    # 1. Rentabilité moyenne positive pour la stratégie optimale
    assert s_opt.mean_pnl > 0.0

    # 2. L'exploitation du rappel filtré (S_t - U_hat_t) bat Avellaneda-Stoikov naïf
    assert s_opt.mean_pnl > s_as.mean_pnl
    assert s_opt.mean_variance_utility > s_as.mean_variance_utility
    assert comp.win_rate_vs_naive_as > 0.60

    # 3. Contrôle d'inventaire pur (naive_as) et domination rendement/risque face à fixed_spread
    assert s_as.mean_rms_inventory < s_fix.mean_rms_inventory
    assert s_opt.mean_pnl > s_fix.mean_pnl
    assert s_opt.mean_variance_utility > s_fix.mean_variance_utility
    assert s_opt.cross_path_sharpe > s_fix.cross_path_sharpe
    assert comp.win_rate_vs_fixed_spread > 0.80

    # 4. Vérifie le rendu du tableau synthétique
    table = comp.format_table()
    assert "kalman_ou" in table and "naive_as" in table and "fixed_spread" in table


def test_finite_horizon_mode_and_input_validation() -> None:
    """Vérifie le mode horizon fini et le rejet des paramètres invalides."""
    policy = _build_policy()
    bt_fin = AMMBacktester(policy, use_finite_horizon=True)
    s_series = 0.005 * np.cos(np.linspace(0.0, 10.0, 100))

    res = bt_fin.run_on_series(s_series, dt=1.0 / 365.0, strategy="kalman_ou", seed=7)
    assert np.isfinite(res.final_pnl)
    assert res.max_abs_inventory <= policy.qp.max_inventory + 1e-12

    with pytest.raises(ValueError):
        AMMBacktester(policy, fixed_half_spread=0.0)
    with pytest.raises(ValueError):
        bt_fin.run_on_series(np.array([0.0]), dt=0.01)
    with pytest.raises(ValueError):
        bt_fin.run_on_series(s_series, dt=0.0)

@pytest.mark.parametrize("initial_inventory", [np.nan, np.inf, -np.inf, 15.1, -15.1])
def test_invalid_initial_inventory_is_rejected_by_both_entry_points(initial_inventory) -> None:
    backtester = AMMBacktester(_build_policy())
    for run in (backtester.run_on_series, backtester.compare_on_series):
        with pytest.raises(ValueError, match="initial_inventory"):
            run(np.array([0.01, 0.01]), dt=1 / 365, initial_inventory=initial_inventory)


def test_multiple_fills_in_one_interval_from_inventory_limit() -> None:
    policy = _build_policy()
    backtester = AMMBacktester(policy)
    limit = policy.qp.max_inventory
    s = np.full(2, 0.01)
    result = backtester.run_on_series(
        s, dt=0.1, strategy="fixed_spread", initial_inventory=limit,
        uniform_draws=(np.array([0.0]), np.array([0.0])),
    )

    assert result.inventory_path[0] == limit
    assert result.n_buys > 1 and result.n_sells > 1
    assert result.inventory_path[-1] == limit + result.n_buys - result.n_sells
    assert result.n_sells >= result.n_buys
    assert result.max_abs_inventory == limit
    assert result.final_pnl == pytest.approx(result.n_trades * backtester.fixed_half_spread)
