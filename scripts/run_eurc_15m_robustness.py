from __future__ import annotations

from pathlib import Path
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from efcfa_amm.backtest import ALL_STRATEGIES, AMMBacktester
from efcfa_amm.calibration import NestedOUCalibrator
from efcfa_amm.dynamics import NestedOUParams
from efcfa_amm.kalman import NestedOUFilter
from efcfa_amm.quoting_policy import OptimalQuotingPolicy, QuotingParams

DATA_15M_PATH = Path("data/processed/eurceur_trades_15m.csv")
FIG_15M_PATH = Path("data/processed/eurc_15m_robustness.png")

PERIODS_PER_YEAR_15M = 4.0 * 24.0 * 365.0  # 35 040 barres de 15 min par an
DT_15M = 1.0 / PERIODS_PER_YEAR_15M
TRAIN_FRACTION = 0.60
PEG_RATE_XOF = 655.957

# Microstructure empirique Kraken (133 690 trades sur 94.6 jours)
KRAKEN_ARRIVAL_RATE = 257_948.0   # ordres / an / côté (lot = 100 EURC)
DEFAULT_MARKET_SHARE = 0.08
LOT_SIZE_EURC = 100.0
MAX_INVENTORY_LOTS = 20.0


def main() -> None:
    if not DATA_15M_PATH.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {DATA_15M_PATH}. Lance d'abord scripts/prepare_eurc_data.py."
        )

    df = pd.read_csv(DATA_15M_PATH)
    df["datetime_utc"] = pd.to_datetime(df["datetime_utc"], utc=True)
    df = df.sort_values("datetime_utc").reset_index(drop=True)

    # Écart relatif normalisé S_t = (P_t - P_peg) / P_peg
    s_all = df["price_ref"].to_numpy(dtype=np.float64) - 1.0
    split_idx = int(len(s_all) * TRAIN_FRACTION)

    s_train = s_all[:split_idx]
    s_test = s_all[split_idx:]
    df_test = df.iloc[split_idx:].reset_index(drop=True)

    print("=" * 84)
    print("1) CALIBRATION MLE HAUTE FRÉQUENCE (15 MIN — IN-SAMPLE : 60 %)")
    print("=" * 84)
    print(f"Barres 15m totales : {len(s_all):,} (taux de ffill = {df['is_filled'].mean():.1%})")
    print(f"Fenêtre IS  : {df['datetime_utc'].iloc[0]} -> {df['datetime_utc'].iloc[split_idx - 1]} ({len(s_train):,} barres)")
    print(f"Fenêtre OOS : {df['datetime_utc'].iloc[split_idx]} -> {df['datetime_utc'].iloc[-1]} ({len(s_test):,} barres)")

    # Point de départ haute fréquence en complément de la grille automatique
    hf_guess = NestedOUParams(kappa=25_000.0, eta=800.0, sigma=0.06, nu=0.01, rho=0.0)
    calibrator = NestedOUCalibrator(dt=DT_15M, peg_rate=PEG_RATE_XOF, fixed_rho=0.0)
    cal_res = calibrator.fit(s_train, initial_params=hf_guess)
    est = cal_res.params

    hl_fast_min = (np.log(2.0) / est.kappa) * PERIODS_PER_YEAR_15M * 15.0
    hl_slow_h = (np.log(2.0) / est.eta) * (PERIODS_PER_YEAR_15M / 4.0)

    var_u_stat = (est.nu**2) / (2.0 * est.eta)
    cov_su_stat = (est.kappa * var_u_stat + est.rho * est.sigma * est.nu) / (est.kappa + est.eta)
    var_s_stat = (est.sigma**2) / (2.0 * est.kappa) + cov_su_stat

    print(f"\nConvergence MLE (15m) : success={cal_res.success} | LL={cal_res.log_likelihood:.2f} | AIC={cal_res.aic:.2f}")
    print(f"  kappa (rappel rapide)     : {est.kappa:10.2f} /an  (demi-vie = {hl_fast_min:6.1f} minutes)")
    print(f"  eta   (rappel structurel) : {est.eta:10.2f} /an  (demi-vie = {hl_slow_h:6.2f} heures)")
    print(f"  sigma (vol. bruit rapide) : {est.sigma * 1e4:10.2f} bps / sqrt(an)")
    print(f"  nu    (vol. dérive lente) : {est.nu * 1e4:10.2f} bps / sqrt(an)")
    print(f"  Écart-type stationnaire   : std(S) = {np.sqrt(var_s_stat) * 1e4:.2f} bps | std(U) = {np.sqrt(var_u_stat) * 1e4:.2f} bps")

    print("\n" + "=" * 84)
    print("2) FILTRAGE DE KALMAN ET BACKTEST OUT-OF-SAMPLE (15 MIN, PART DE MARCHÉ = 8 %)")
    print("=" * 84)
    kf_oos = NestedOUFilter(est, dt=DT_15M).filter(s_test, init_stationary=True)
    std_innov = kf_oos.innovations / np.sqrt(kf_oos.innovation_vars)
    print(f"Innovations normalisées OOS : moyenne = {np.mean(std_innov):+.4f} | écart-type = {np.std(std_innov):.4f}")
    print(f"Parité latente filtrée U_hat: min = {np.min(kf_oos.u_hat) * 1e4:+.2f} bps | max = {np.max(kf_oos.u_hat) * 1e4:+.2f} bps")

    qp_base = QuotingParams(
        gamma=15.0,
        arrival_rate=KRAKEN_ARRIVAL_RATE * DEFAULT_MARKET_SHARE,
        kappa_intensity=4_000.0,
        trade_size=1.0,
        max_inventory=MAX_INVENTORY_LOTS,
        min_half_spread=0.0001,
    )
    policy_base = OptimalQuotingPolicy(dynamics_params=est, quoting_params=qp_base)
    w_s, w_u, w_peg = policy_base.stationary_solution.reservation_weights
    q0 = policy_base.quote(s=0.0, u_hat=0.0, inventory=0.0)
    print(f"Poids de réservation (15m)  : w_S={w_s:.3f} | w_U={w_u:.3f} | w_peg={w_peg:.3f}")
    print(f"Spread total à l'équilibre  : {q0.total_spread_bps:.2f} bps (demi-spread = {q0.half_spread * 1e4:.2f} bps)")

    backtester_base = AMMBacktester(policy=policy_base, use_finite_horizon=False)
    res_base = backtester_base.compare_on_series(s_series=s_test, dt=DT_15M, seed=42)

    header = (
        f"\n{'Stratégie':<14} | {'PnL (FCFA)':>12} | {'PnL (bps/lot)':>13} | "
        f"{'Sharpe OOS':>10} | {'Max DD (FCFA)':>13} | {'RMS Inv':>8} | {'Trades':>7}"
    )
    print(header)
    print("-" * len(header))
    for name in ALL_STRATEGIES:
        r = res_base[name]
        pnl_fcfa = r.final_pnl_xof * LOT_SIZE_EURC
        pnl_bps = r.final_pnl * 1e4
        dd_fcfa = r.max_drawdown * PEG_RATE_XOF * LOT_SIZE_EURC
        print(
            f"{name:<14} | {pnl_fcfa:>12.2f} | {pnl_bps:>13.2f} | "
            f"{r.sharpe_ratio:>10.2f} | {dd_fcfa:>13.2f} | {r.rms_inventory:>8.2f} | {r.n_trades:>7d}"
        )

    gain_vs_as = (res_base["kalman_ou"].final_pnl_xof - res_base["naive_as"].final_pnl_xof) * LOT_SIZE_EURC
    gain_vs_fix = (res_base["kalman_ou"].final_pnl_xof - res_base["fixed_spread"].final_pnl_xof) * LOT_SIZE_EURC
    pct_vs_as = (res_base["kalman_ou"].final_pnl / res_base["naive_as"].final_pnl - 1.0) * 100.0
    pct_vs_fix = (res_base["kalman_ou"].final_pnl / res_base["fixed_spread"].final_pnl - 1.0) * 100.0
    print(f"\nSurperformance kalman_ou (15m) : +{gain_vs_as:.2f} FCFA ({pct_vs_as:+.2f}%) vs naive_as | +{gain_vs_fix:.2f} FCFA ({pct_vs_fix:+.2f}%) vs fixed_spread")

    print("\n" + "=" * 84)
    print("3) SENSIBILITÉ À LA PART DE MARCHÉ CAPTÉE PAR L'AMM (15 MIN OOS)")
    print("=" * 84)
    sens_header = (
        f"{'Part marché':>11} | {'kalman_ou (FCFA)':>16} | {'naive_as (FCFA)':>15} | "
        f"{'fixed_spread (FCFA)':>19} | {'Gain vs AS':>11}"
    )
    print(sens_header)
    print("-" * len(sens_header))

    for share in (0.04, 0.08, 0.12):
        qp_s = QuotingParams(
            gamma=15.0,
            arrival_rate=KRAKEN_ARRIVAL_RATE * share,
            kappa_intensity=4_000.0,
            trade_size=1.0,
            max_inventory=MAX_INVENTORY_LOTS,
            min_half_spread=0.0001,
        )
        pol_s = OptimalQuotingPolicy(dynamics_params=est, quoting_params=qp_s)
        comp_s = AMMBacktester(policy=pol_s).compare_on_series(s_series=s_test, dt=DT_15M, seed=42)
        p_opt = comp_s["kalman_ou"].final_pnl_xof * LOT_SIZE_EURC
        p_as = comp_s["naive_as"].final_pnl_xof * LOT_SIZE_EURC
        p_fix = comp_s["fixed_spread"].final_pnl_xof * LOT_SIZE_EURC
        rel_gain = (p_opt / p_as - 1.0) * 100.0
        print(f"{share:>10.0%} | {p_opt:>16.2f} | {p_as:>15.2f} | {p_fix:>19.2f} | {rel_gain:>+10.2f}%")

    # 4. Graphique haute fréquence 15m
    dates = df_test["datetime_utc"]
    s_bps = s_test * 1e4
    u_bps = kf_oos.u_hat * 1e4

    fig, axes = plt.subplots(3, 1, figsize=(13, 11), constrained_layout=True)

    # Panneau 1 : Série complète OOS 15m
    ax0 = axes[0]
    ax0.plot(dates, s_bps, color="#94a3b8", linewidth=0.7, alpha=0.85, label="Spot 15m observé $S_t$ (bps)")
    ax0.plot(dates, u_bps, color="#1d4ed8", linewidth=1.5, label="Parité latente filtrée $\\hat{U}_t$ (Kalman 15m, bps)")
    ax0.axhline(0.0, color="#0f172a", linestyle="--", linewidth=0.8, alpha=0.6)
    ax0.set_title("EURC/EUR Haute Fréquence (15 min) : Décomposition $S_t$ vs $\\hat{U}_t$ Out-of-Sample", fontweight="bold")
    ax0.set_ylabel("Écart au peg (bps)")
    ax0.legend(loc="lower left")
    ax0.grid(True, alpha=0.25)

    # Panneau 2 : Zoom 15m sur le choc du 23 novembre 2026
    shock_mask = (dates >= "2026-11-23 06:00") & (dates <= "2026-11-24 12:00")
    ax1 = axes[1]
    ax1.plot(dates[shock_mask], s_bps[shock_mask], color="#dc2626", marker="o", markersize=3, linewidth=1.2, label="Spot 15m $S_t$ (choc du 23 nov.)")
    ax1.plot(dates[shock_mask], u_bps[shock_mask], color="#1d4ed8", linewidth=2.0, label="Parité latente $\\hat{U}_t$ (Kalman 15m)")
    ax1.axhline(0.0, color="#0f172a", linestyle="--", linewidth=0.8, alpha=0.6)
    ax1.set_title("Résolution 15 min du choc du 23 novembre 2026 : absorption du pic de liquidité", fontweight="bold")
    ax1.set_ylabel("Écart au peg (bps)")
    ax1.legend(loc="upper left")
    ax1.grid(True, alpha=0.25)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%d %b %Hh"))

    # Panneau 3 : PnL cumulé en FCFA (15m)
    ax2 = axes[2]
    colors = {"kalman_ou": "#15803d", "naive_as": "#2563eb", "fixed_spread": "#d97706"}
    labels = {
        "kalman_ou": "AMM Optimal (Kalman + OU imbriqué, 15m)",
        "naive_as": "Avellaneda-Stoikov naïf ($B_s = B_u = 0$)",
        "fixed_spread": "AMM à spread fixe",
    }
    for name in ALL_STRATEGIES:
        pnl_curve = res_base[name].wealth_path * PEG_RATE_XOF * LOT_SIZE_EURC
        ax2.plot(dates, pnl_curve, color=colors[name], linewidth=1.6, label=labels[name])

    ax2.set_title("Richesse cumulée Mark-to-Market Out-of-Sample (15 min, FCFA, lot = 100 EURC)", fontweight="bold")
    ax2.set_ylabel("PnL cumulé (FCFA)")
    ax2.set_xlabel("Date (UTC)")
    ax2.legend(loc="upper left")
    ax2.grid(True, alpha=0.25)

    fig.savefig(FIG_15M_PATH, dpi=180)
    print(f"\nGraphique 15m sauvegardé : {FIG_15M_PATH}")


if __name__ == "__main__":
    main()