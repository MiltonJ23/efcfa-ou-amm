from __future__ import annotations

from pathlib import Path
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from efcfa_amm.backtest import ALL_STRATEGIES, AMMBacktester
from efcfa_amm.calibration import NestedOUCalibrator
from efcfa_amm.kalman import NestedOUFilter
from efcfa_amm.quoting_policy import OptimalQuotingPolicy, QuotingParams

DATA_PATH = Path("data/processed/eurceur_merged_1h.csv")
FIG_PATH = Path("data/processed/eurc_empirical_analysis.png")

HOURS_PER_YEAR = 24.0 * 365.0
DT_1H = 1.0 / HOURS_PER_YEAR
TRAIN_FRACTION = 0.60
PEG_RATE_XOF = 655.957

# Microstructure Kraken et part de marché captée par l'AMM (8 % du flux total)
KRAKEN_ARRIVAL_RATE = 257_948.0
AMM_MARKET_SHARE = 0.08
AMM_ARRIVAL_RATE = KRAKEN_ARRIVAL_RATE * AMM_MARKET_SHARE  # ~20 636 ordres/an/côté
LOT_SIZE_EURC = 100.0
MAX_INVENTORY_LOTS = 20.0


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    df["datetime_utc"] = pd.to_datetime(df["datetime_utc"], utc=True)
    df = df.sort_values("datetime_utc").reset_index(drop=True)

    s_all = df["price_ref"].to_numpy(dtype=np.float64) - 1.0
    split_idx = int(len(s_all) * TRAIN_FRACTION)

    s_train = s_all[:split_idx]
    s_test = s_all[split_idx:]
    df_test = df.iloc[split_idx:].reset_index(drop=True)

    # 1. Calibration In-Sample et filtrage Out-of-Sample
    est = NestedOUCalibrator(dt=DT_1H, peg_rate=PEG_RATE_XOF, fixed_rho=0.0).fit(s_train).params
    kf_oos = NestedOUFilter(est, dt=DT_1H).filter(s_test, init_stationary=True)

    # 2. Backtest OOS sous intensité AMM réaliste (lambda * dt < 1)
    qp = QuotingParams(
        gamma=15.0,
        arrival_rate=AMM_ARRIVAL_RATE,
        kappa_intensity=4_000.0,
        trade_size=1.0,
        max_inventory=MAX_INVENTORY_LOTS,
        min_half_spread=0.0001,
    )
    policy = OptimalQuotingPolicy(dynamics_params=est, quoting_params=qp)
    backtester = AMMBacktester(policy=policy, use_finite_horizon=False)
    results = backtester.compare_on_series(s_series=s_test, dt=DT_1H, seed=42)

    print(f"=== BACKTEST OOS RÉALISTE (Part de marché AMM = {AMM_MARKET_SHARE:.0%}) ===")
    header = (
        f"{'Stratégie':<14} | {'PnL (FCFA)':>12} | {'Sharpe OOS':>10} | "
        f"{'Max DD (FCFA)':>13} | {'RMS Inv (lots)':>14} | {'Max |q|':>8} | {'Trades':>7}"
    )
    print(header)
    print("-" * len(header))
    for name in ALL_STRATEGIES:
        r = results[name]
        pnl_fcfa = r.final_pnl_xof * LOT_SIZE_EURC
        dd_fcfa = r.max_drawdown * PEG_RATE_XOF * LOT_SIZE_EURC
        print(
            f"{name:<14} | {pnl_fcfa:>12.2f} | {r.sharpe_ratio:>10.2f} | "
            f"{dd_fcfa:>13.2f} | {r.rms_inventory:>14.2f} | {r.max_abs_inventory:>8.1f} | {r.n_trades:>7d}"
        )

    # 3. Génération de la figure en 3 panneaux
    dates = df_test["datetime_utc"]
    s_bps = s_test * 1e4
    u_bps = kf_oos.u_hat * 1e4

    fig, axes = plt.subplots(3, 1, figsize=(13, 11), constrained_layout=True)

    # Panneau 1 : Spot observé S_t vs Parité latente filtrée U_hat_t (OOS complet)
    ax0 = axes[0]
    ax0.plot(dates, s_bps, color="#94a3b8", linewidth=0.9, alpha=0.85, label="Spot observé $S_t$ (bps)")
    ax0.plot(dates, u_bps, color="#1d4ed8", linewidth=1.6, label="Parité latente filtrée $\\hat{U}_t$ (Kalman, bps)")
    ax0.axhline(0.0, color="#0f172a", linestyle="--", linewidth=0.8, alpha=0.6)
    ax0.set_title("EURC/EUR Out-of-Sample : Décomposition du spot $S_t$ et de la parité latente $\\hat{U}_t$", fontweight="bold")
    ax0.set_ylabel("Écart au peg (bps)")
    ax0.legend(loc="lower left")
    ax0.grid(True, alpha=0.25)

    # Panneau 2 : Zoom sur le choc de liquidité du 23 novembre 2026
    shock_mask = (dates >= "2026-11-21") & (dates <= "2026-11-26")
    ax1 = axes[1]
    ax1.plot(dates[shock_mask], s_bps[shock_mask], color="#dc2626", marker="o", markersize=3, linewidth=1.2, label="Spot observé $S_t$ (choc du 23 nov.)")
    ax1.plot(dates[shock_mask], u_bps[shock_mask], color="#1d4ed8", linewidth=2.0, label="Parité latente $\\hat{U}_t$ (filtrage du choc)")
    ax1.axhline(0.0, color="#0f172a", linestyle="--", linewidth=0.8, alpha=0.6)
    ax1.set_title("Zoom sur le choc de liquidité du 23 novembre 2026 : protection contre la sélection adverse", fontweight="bold")
    ax1.set_ylabel("Écart au peg (bps)")
    ax1.legend(loc="upper left")
    ax1.grid(True, alpha=0.25)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%d %b %Hh"))

    # Panneau 3 : PnL cumulé en FCFA des trois stratégies
    ax2 = axes[2]
    colors = {"kalman_ou": "#15803d", "naive_as": "#2563eb", "fixed_spread": "#d97706"}
    labels = {
        "kalman_ou": "AMM Optimal (Kalman + OU imbriqué)",
        "naive_as": "Avellaneda-Stoikov naïf ($B_s = B_u = 0$)",
        "fixed_spread": "AMM à spread fixe",
    }
    for name in ALL_STRATEGIES:
        pnl_curve = results[name].wealth_path * PEG_RATE_XOF * LOT_SIZE_EURC
        ax2.plot(dates, pnl_curve, color=colors[name], linewidth=1.6, label=labels[name])

    ax2.set_title("Richesse cumulée Mark-to-Market Out-of-Sample (FCFA, lot = 100 EURC)", fontweight="bold")
    ax2.set_ylabel("PnL cumulé (FCFA)")
    ax2.set_xlabel("Date (UTC)")
    ax2.legend(loc="upper left")
    ax2.grid(True, alpha=0.25)

    fig.savefig(FIG_PATH, dpi=180)
    print(f"\nGraphique sauvegardé : {FIG_PATH}")


if __name__ == "__main__":
    main()