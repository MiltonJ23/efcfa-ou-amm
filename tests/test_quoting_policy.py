import numpy as np
import pytest

from efcfa_amm.dynamics import NestedOUParams
from efcfa_amm.quoting_policy import OptimalQuotingPolicy, QuotingParams


def _default_policy() -> OptimalQuotingPolicy:
    dyn = NestedOUParams(kappa=60.0, eta=4.0, sigma=0.025, nu=0.01, rho=0.0)
    qp = QuotingParams(
        gamma=5.0,
        arrival_rate=5_000.0,
        kappa_intensity=1_500.0,
        trade_size=1.0,
        max_inventory=20.0,
        terminal_penalty=0.0,
    )
    return OptimalQuotingPolicy(dyn, qp)


def test_quoting_params_validation() -> None:
    """Vérifie le rejet des paramètres économiques invalides."""
    with pytest.raises(ValueError):
        QuotingParams(gamma=0.0, arrival_rate=100.0, kappa_intensity=100.0)
    with pytest.raises(ValueError):
        QuotingParams(gamma=1.0, arrival_rate=-10.0, kappa_intensity=100.0)
    with pytest.raises(ValueError):
        QuotingParams(gamma=1.0, arrival_rate=100.0, kappa_intensity=0.0)
    with pytest.raises(ValueError):
        QuotingParams(gamma=1.0, arrival_rate=100.0, kappa_intensity=100.0, max_inventory=0.0)
    with pytest.raises(ValueError):
        QuotingParams(gamma=1.0, arrival_rate=100.0, kappa_intensity=100.0, min_half_spread=-1e-4)


def test_stationary_riccati_satisfies_algebraic_equations() -> None:
    """Vérifie que (A_q*, B_s*, B_u*) annule exactement les équations algébriques de Riccati."""
    policy = _default_policy()
    sol = policy.stationary_solution

    # 1. Équation quadratique sur A_q* : phi - 4 * eta0 * A_q*^2 = 0
    res_aq = policy.phi - 4.0 * policy.eta0 * (sol.a_q**2)
    assert np.isclose(res_aq, 0.0, atol=1e-14)

    # 2. Système linéaire sur B* : (M^T - 4*eta0*A_q* I) B* = d
    kappa, eta = policy.dynamics.kappa, policy.dynamics.eta
    rate = 4.0 * policy.eta0 * sol.a_q
    res_bs = -(kappa + rate) * sol.b_s + kappa
    res_bu = kappa * sol.b_s - (eta + rate) * sol.b_u - kappa
    assert np.isclose(res_bs, 0.0, atol=1e-12)
    assert np.isclose(res_bu, 0.0, atol=1e-12)

    # 3. Les poids de réservation (w_S, w_U, w_peg) forment une combinaison convexe stricte
    w_s, w_u, w_peg = sol.reservation_weights
    assert w_s > 0.0 and w_u > 0.0 and w_peg > 0.0
    assert np.isclose(w_s + w_u + w_peg, 1.0, atol=1e-14)


def test_finite_horizon_riccati_matches_closed_form_and_converges() -> None:
    """Vérifie la cohérence entre EDO numérique, formule fermée tanh et régime stationnaire."""
    dyn = NestedOUParams(kappa=50.0, eta=3.0, sigma=0.03, nu=0.01)
    qp = QuotingParams(
        gamma=4.0,
        arrival_rate=2_000.0,
        kappa_intensity=1_000.0,
        terminal_penalty=2e-4,
    )
    policy = OptimalQuotingPolicy(dyn, qp)

    horizon = 2.0  # 2 ans -> convergence complète vers le stationnaire
    fin = policy.solve_finite_horizon(horizon=horizon, n_points=300)
    stat = policy.stationary_solution

    assert fin.tau_grid is not None
    assert fin.a_q_path is not None

    # Condition terminale à tau = 0
    assert policy.coefficients(0.0) == (qp.terminal_penalty, 0.0, 0.0)

    # Accord exact entre la trajectoire numérique A_q(tau) et la formule fermée tanh
    expected_aq = policy.analytical_a_q(fin.tau_grid)
    assert np.allclose(fin.a_q_path, expected_aq, rtol=1e-7, atol=1e-10)

    # Convergence vers la solution stationnaire lorsque tau est grand
    assert np.isclose(fin.a_q, stat.a_q, rtol=1e-5)
    assert np.isclose(fin.b_s, stat.b_s, rtol=1e-4)
    assert np.isclose(fin.b_u, stat.b_u, rtol=1e-4)


def test_inventory_skew_symmetry_and_spread_monotonicity() -> None:
    """Vérifie le biais d'inventaire, la symétrie et la monotonie du spread."""
    policy = _default_policy()

    q_zero = policy.quote(s=0.0, u_hat=0.0, inventory=0.0)
    q_long = policy.quote(s=0.0, u_hat=0.0, inventory=5.0)
    q_short = policy.quote(s=0.0, u_hat=0.0, inventory=-5.0)

    # Inventaire nul au peg -> cotation parfaitement symétrique
    assert np.isclose(q_zero.skew, 0.0, atol=1e-15)
    assert np.isclose(q_zero.delta_bid, q_zero.delta_ask, atol=1e-15)

    # Inventaire long -> baisse du prix de réservation pour décourager l'achat et inciter la vente
    assert q_long.reservation_s < 0.0
    assert q_long.delta_bid > q_zero.delta_bid
    assert q_long.delta_ask < q_zero.delta_ask

    # Symétrie exacte long / short
    assert np.isclose(q_long.delta_bid, q_short.delta_ask, atol=1e-14)
    assert np.isclose(q_long.delta_ask, q_short.delta_bid, atol=1e-14)
    assert np.isclose(q_long.total_spread_bps, q_zero.total_spread_bps, atol=1e-12)

    # Courbe de prix AMM : une taille de trade plus grande élargit strictement le spread
    q_large = policy.quote(s=0.0, u_hat=0.0, inventory=0.0, trade_size=5.0)
    assert q_large.half_spread > q_zero.half_spread

    # Une aversion au risque plus élevée élargit le spread
    high_risk_policy = OptimalQuotingPolicy(
        policy.dynamics,
        QuotingParams(
            gamma=20.0,
            arrival_rate=policy.qp.arrival_rate,
            kappa_intensity=policy.qp.kappa_intensity,
        ),
    )
    assert high_risk_policy.quote(0.0, 0.0, 0.0).half_spread > q_zero.half_spread


def test_nested_ou_drift_anticipation_vs_naive_as() -> None:
    """Vérifie que la politique exploite (S_t - U_hat_t) contrairement à Avellaneda-Stoikov naïf."""
    policy = _default_policy()

    # Cas 1 : Spot au-dessus de l'équilibre latent (S_t = +1%, U_hat_t = 0) -> anticipation de baisse
    q_opt_high = policy.quote(s=0.01, u_hat=0.0, inventory=0.0)
    q_naive_high = policy.naive_avellaneda_stoikov_quote(s=0.01, inventory=0.0)
    assert np.isclose(q_naive_high.reservation_s, 0.01, atol=1e-15)
    assert 0.0 < q_opt_high.reservation_s < 0.01
    assert q_opt_high.delta_ask < q_opt_high.delta_bid

    # Cas 2 : Équilibre latent au-dessus du spot (S_t = 0, U_hat_t = +1%) -> anticipation de hausse
    q_opt_bull = policy.quote(s=0.0, u_hat=0.01, inventory=0.0)
    assert q_opt_bull.reservation_s > 0.0
    assert q_opt_bull.delta_bid < q_opt_bull.delta_ask

    # Cas 3 : S_t == U_hat_t > 0 -> rappel lent (eta) vers le peg officiel 0
    q_opt_peg_pull = policy.quote(s=0.01, u_hat=0.01, inventory=0.0)
    assert 0.0 < q_opt_peg_pull.reservation_s < 0.01

    # Cohérence de la conversion en taux XOF/EUR
    peg = policy.dynamics.peg_rate
    assert np.isclose(q_opt_high.bid_rate, peg * (1.0 + q_opt_high.bid_s))
    assert np.isclose(q_opt_high.ask_rate, peg * (1.0 + q_opt_high.ask_s))


def test_inventory_limits_disable_saturated_side() -> None:
    """Vérifie la désactivation stricte du Bid à +Q_max et de l'Ask à -Q_max."""
    policy = _default_policy()
    q_max = policy.qp.max_inventory

    # Inventaire saturé à l'achat (+Q_max) -> Bid coupé, Ask maintenu
    q_at_max = policy.quote(s=0.0, u_hat=0.0, inventory=q_max)
    assert not q_at_max.bid_active
    assert q_at_max.ask_active
    assert np.isinf(q_at_max.delta_bid)
    lam_b, lam_a = policy.arrival_intensities(q_at_max.delta_bid, q_at_max.delta_ask)
    assert lam_b == 0.0 and lam_a > 0.0

    # Inventaire saturé à la vente (-Q_max) -> Ask coupé, Bid maintenu
    q_at_min = policy.quote(s=0.0, u_hat=0.0, inventory=-q_max)
    assert q_at_min.bid_active
    assert not q_at_min.ask_active
    assert np.isinf(q_at_min.delta_ask)
    lam_b_min, lam_a_min = policy.arrival_intensities(q_at_min.delta_bid, q_at_min.delta_ask)
    assert lam_b_min > 0.0 and lam_a_min == 0.0


def test_rigid_peg_degenerate_case() -> None:
    """Vérifie le fonctionnement propre lorsque nu = 0 (peg rigide, U_t = 0)."""
    rigid_dyn = NestedOUParams(kappa=60.0, eta=4.0, sigma=0.02, nu=0.0)
    qp = QuotingParams(gamma=5.0, arrival_rate=4_000.0, kappa_intensity=1_200.0)
    policy = OptimalQuotingPolicy(rigid_dyn, qp)

    quote = policy.quote(s=0.005, u_hat=0.0, inventory=0.0)
    assert quote.bid_active and quote.ask_active
    assert 0.0 < quote.reservation_s < 0.005
    assert quote.total_spread_bps > 0.0