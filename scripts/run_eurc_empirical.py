from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from efcfa_amm.backtest import ALL_STRATEGIES, AMMBacktester
from efcfa_amm.calibration import NestedOUCalibrator
from efcfa_amm.kalman import NestedOUFilter
from efcfa_amm.quoting_policy import OptimalQuotingPolicy, QuotingParams

DATA_PATH = Path("data/processed/eurceur_merged_1h.csv")
OUT_PATHS_CSV = Path("data/processed/oos_backtest_paths.csv")

HOURS_PER_YEAR = 24.0 * 365.0
DT_1H = 1.0 / HOURS_PER_YEAR
TRAIN_FRACTION = 0.60
PEG_RATE_XOF = 655.957

# Paramètres de microstructure issus de prepare_eurc_data.py
EMPIRICAL_ARRIVAL_RATE = 257_948.0   # ordres / an / côté (1 lot = 100 EURC)
LOT_SIZE_EURC = 100.0                # volume médian observé sur Kraken
MAX_INVENTORY_LOTS = 20.0            # +/- 2 000 EURC d'exposition maximale


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Fichier introuvable : {DATA_PATH}. Lance d'abord prepare_eurc_data.py.")

    df = pd.read_csv(DATA_PATH)
    df["datetime_utc"] = pd.to_datetime(df["datetime_utc"], utc=True)
    df = df.sort_values("datetime_utc").reset_index(drop=True)

    # Écart relatif normalisé S_t = (P_t - P_peg) / P_peg autour de P_peg = 1.0000
    s_all = df["price_ref"].to_numpy(dtype=np.float64) - 1.0

    split_idx = int(len(s_all) * TRAIN_FRACTION)
    s_train = s_all[:split_idx]
    s_test = s_all[split_idx:]
    df_test = df.iloc[split_idx:].reset_index(drop=True)

    print("=" * 78)
    print("1) CALIBRATION MLE (IN-SAMPLE : 60 %)")
    print("=" * 78)
    print(f"Fenêtre IS  : {df['datetime_utc'].iloc[0]} -> {df['datetime_utc'].iloc[split_idx - 1]} ({len(s_train)} h)")
    print(f"Fenêtre OOS : {df['datetime_utc'].iloc[split_idx]} -> {df['datetime_utc'].iloc[-1]} ({len(s_test)} h)")

    calibrator = NestedOUCalibrator(dt=DT_1H, peg_rate=PEG_RATE_XOF, fixed_rho=0.0)
    cal_res = calibrator.fit(s_train)
    est = cal_res.params

    hl_fast_h = (np.log(2.0) / est.kappa) * HOURS_PER_YEAR
    hl_slow_h = (np.log(2.0) / est.eta) * HOURS_PER_YEAR
    var_u_stat = (est.nu ** 2) / (2.0 * est.eta)
    cov_su_stat = (est.kappa * var_u_stat + est.rho * est.sigma * est.nu) / (est.kappa + est.eta)
    var_s_stat = (est.sigma ** 2) / (2.0 * est.kappa) + cov_su_stat
    std_s_stat_bps = np.sqrt(var_s_stat) * 1e4
    std_u_stat_bps = np.sqrt(var_u_stat) * 1e4

    print(f"\nConvergence MLE : success={cal_res.success} | LL={cal_res.log_likelihood:.2f} | AIC={cal_res.aic:.2f}")
    print(f"  kappa (rappel court terme) : {est.kappa:10.2f} /an  (demi-vie = {hl_fast_h:6.2f} heures)")
    print(f"  eta   (rappel structurel)  : {est.eta:10.2f} /an  (demi-vie = {hl_slow_h:6.1f} heures = {hl_slow_h / 24.0:.2f} jours)")
    print(f"  sigma (vol. bruit rapide)  : {est.sigma * 1e4:10.2f} bps / sqrt(an)")
    print(f"  nu    (vol. dérive lente)  : {est.nu * 1e4:10.2f} bps / sqrt(an)")
    print(f"  Écart-type stationnaire    : std(S) = {std_s_stat_bps:.2f} bps | std(U) = {std_u_stat_bps:.2f} bps")

    print("\n" + "=" * 78)
    print("2) DIAGNOSTIC DU FILTRE DE KALMAN (OUT-OF-SAMPLE : 40 %)")
    print("=" * 78)
    kf = NestedOUFilter(est, dt=DT_1H)
    kf_oos = kf.filter(s_test, init_stationary=True)
    std_innov = kf_oos.innovations / np.sqrt(kf_oos.innovation_vars)

    print(f"Innovations normalisées OOS : moyenne = {np.mean(std_innov):+.4f} | écart-type = {np.std(std_innov):.4f}")
    print(f"Parité latente filtrée U_hat: min = {np.min(kf_oos.u_hat) * 1e4:+.2f} bps | max = {np.max(kf_oos.u_hat) * 1e4:+.2f} bps")

    print("\n" + "=" * 78)
    print("3) BACKTEST OUT-OF-SAMPLE SUR TRAJECTOIRE RÉELLE EURC/EUR")
    print("=" * 78)
    # Sensibilité k calibrée sur la microstructure EURC (~4 000 => demi-spread minimal ~2.5 bps)
    quoting_params = QuotingParams(
        gamma=15.0,
        arrival_rate=EMPIRICAL_ARRIVAL_RATE,
        kappa_intensity=4_000.0,
        trade_size=1.0,
        max_inventory=MAX_INVENTORY_LOTS,
        min_half_spread=0.0001,  # plancher de frais de 1 bps par côté
    )
    policy = OptimalQuotingPolicy(dynamics_params=est, quoting_params=quoting_params)
    sol = policy.stationary_solution
    w_s, w_u, w_peg = sol.reservation_weights
    q0 = policy.quote(s=0.0, u_hat=0.0, inventory=0.0)

    print(f"Poids du prix de réservation : w_S={w_s:.3f} | w_U={w_u:.3f} | w_peg={w_peg:.3f}")
    print(f"Spread total à l'équilibre   : {q0.total_spread_bps:.2f} bps (demi-spread = {q0.half_spread * 1e4:.2f} bps)")

    backtester = AMMBacktester(policy=policy, use_finite_horizon=False)
    oos_results = backtester.compare_on_series(s_series=s_test, dt=DT_1H, seed=42)

    header = (
        f"\n{'Stratégie':<14} | {'PnL (FCFA)':>12} | {'PnL (bps/lot)':>13} | "
        f"{'Sharpe OOS':>10} | {'Max DD (FCFA)':>13} | {'RMS Inv (lots)':>14} | {'Trades':>7}"
    )
    print(header)
    print("-" * len(header))

    for name in ALL_STRATEGIES:
        res = oos_results[name]
        pnl_fcfa = res.final_pnl_xof * LOT_SIZE_EURC
        pnl_bps = res.final_pnl * 1e4
        dd_fcfa = res.max_drawdown * PEG_RATE_XOF * LOT_SIZE_EURC
        print(
            f"{name:<14} | {pnl_fcfa:>12.2f} | {pnl_bps:>13.2f} | "
            f"{res.sharpe_ratio:>10.2f} | {dd_fcfa:>13.2f} | {res.rms_inventory:>14.2f} | {res.n_trades:>7d}"
        )

    # Export des trajectoires OOS pour analyse / graphiques
    export_df = pd.DataFrame(
        {
            "datetime_utc": df_test["datetime_utc"],
            "s_bps": s_test * 1e4,
            "u_hat_bps": kf_oos.u_hat * 1e4,
            "pnl_kalman_ou_fcfa": oos_results["kalman_ou"].wealth_path * PEG_RATE_XOF * LOT_SIZE_EURC,
            "pnl_naive_as_fcfa": oos_results["naive_as"].wealth_path * PEG_RATE_XOF * LOT_SIZE_EURC,
            "pnl_fixed_spread_fcfa": oos_results["fixed_spread"].wealth_path * PEG_RATE_XOF * LOT_SIZE_EURC,
            "inv_kalman_ou_lots": oos_results["kalman_ou"].inventory_path,
            "inv_naive_as_lots": oos_results["naive_as"].inventory_path,
            "inv_fixed_spread_lots": oos_results["fixed_spread"].inventory_path,
        }
    )
    export_df.to_csv(OUT_PATHS_CSV, index=False)
    print(f"\nTrajectoires OOS sauvegardées dans : {OUT_PATHS_CSV}")


if __name__ == "__main__":
    main()