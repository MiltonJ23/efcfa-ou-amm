from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

HOURS_PER_YEAR = 24.0 * 365.0
TRAIN_FRACTION = 0.60


def load_ohlc_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["datetime_utc"] = pd.to_datetime(df["datetime_utc"], utc=True)
    df = df.sort_values("datetime_utc").drop_duplicates("datetime_utc").set_index("datetime_utc")
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    if "vwap" in df.columns:
        df["vwap"] = df["vwap"].astype(float)
    else:
        df["vwap"] = np.nan
    df["trades"] = df["trades"].astype(int)
    return df[["open", "high", "low", "close", "vwap", "volume", "trades"]]


def load_trades_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["datetime_utc"] = pd.to_datetime(df["datetime_utc"], utc=True)
    df["price"] = df["price"].astype(float)
    df["volume"] = df["volume"].astype(float)
    df = df.sort_values("datetime_utc").set_index("datetime_utc")
    return df


def resample_trades(trades: pd.DataFrame, freq: str = "1h") -> pd.DataFrame:
    tmp = trades.copy()
    tmp["notional"] = tmp["price"] * tmp["volume"]
    tmp["is_buy"] = (tmp["side"] == "b").astype(int) if "side" in tmp.columns else 0
    tmp["is_sell"] = (tmp["side"] == "s").astype(int) if "side" in tmp.columns else 0

    ohlc = tmp["price"].resample(freq, label="left", closed="left").ohlc()
    agg = tmp.resample(freq, label="left", closed="left").agg(
        volume=("volume", "sum"),
        notional=("notional", "sum"),
        trades=("price", "count"),
        buy_trades=("is_buy", "sum"),
        sell_trades=("is_sell", "sum"),
    )
    bars = ohlc.join(agg)
    bars["vwap"] = np.where(bars["volume"] > 0, bars["notional"] / bars["volume"], np.nan)
    return bars.drop(columns=["notional"])


def align_regular_grid(df: pd.DataFrame, freq: str) -> pd.DataFrame:
    full_idx = pd.date_range(df.index.min(), df.index.max(), freq=freq, tz="UTC")
    aligned = df.reindex(full_idx)
    aligned.index.name = "datetime_utc"

    aligned["is_filled"] = aligned["close"].isna()
    # Prix de référence : VWAP quand il y a du volume, sinon close
    raw_ref = aligned["vwap"].where(aligned["vwap"].notna() & (aligned["vwap"] > 0), aligned["close"])
    aligned["price_ref"] = raw_ref.ffill().bfill()
    aligned["close"] = aligned["close"].ffill().bfill()
    for col in ["open", "high", "low"]:
        aligned[col] = aligned[col].fillna(aligned["close"])
    for col in ["volume", "trades", "buy_trades", "sell_trades"]:
        if col in aligned.columns:
            aligned[col] = aligned[col].fillna(0.0)

    aligned["log_dev"] = np.log(aligned["price_ref"])
    aligned["dev_bps"] = aligned["log_dev"] * 1e4
    return aligned


def quick_ou_diagnostics(y: np.ndarray, dt_years: float) -> dict[str, float]:
    """Estimation OLS rapide d'un OU scalaire (diagnostic de départ avant Kalman/MLE)."""
    y_lag = y[:-1]
    y_next = y[1:]
    X = np.column_stack([np.ones_like(y_lag), y_lag])
    mu_hat, phi_hat = np.linalg.lstsq(X, y_next, rcond=None)[0]
    resid = y_next - (mu_hat + phi_hat * y_lag)
    sigma_eps = float(np.std(resid, ddof=2))

    if 0.0 < phi_hat < 1.0:
        kappa = float(-np.log(phi_hat) / dt_years)
        theta = float(mu_hat / (1.0 - phi_hat))
        sigma = float(sigma_eps * np.sqrt(2.0 * kappa / (1.0 - phi_hat**2)))
        half_life_h = float(np.log(2.0) / kappa * HOURS_PER_YEAR)
    else:
        kappa, theta, sigma, half_life_h = np.nan, np.nan, np.nan, np.nan

    return {
        "phi": float(phi_hat),
        "kappa_yr": kappa,
        "half_life_hours": half_life_h,
        "theta_bps": theta * 1e4 if np.isfinite(theta) else np.nan,
        "sigma_bps_yr": sigma * 1e4 if np.isfinite(sigma) else np.nan,
    }


def main() -> None:
    print("1) Chargement des fichiers bruts...")
    q3_1h = load_ohlc_csv(RAW_DIR / "eurceur_ohlcvt_2026Q3_60m.csv")
    trades = load_trades_csv(RAW_DIR / "eurceur_trades.csv")

    # Inspection des extrêmes expliquant std=12.29 bps sur les trades
    trades["dev_bps"] = np.log(trades["price"]) * 1e4
    q01, q99 = np.percentile(trades["dev_bps"], [0.1, 99.9])
    top_outliers = trades.assign(_abs_dev=trades["dev_bps"].abs()).nlargest(5, "_abs_dev")
    print("\n--- Diagnostic micro-structure (eurceur_trades.csv) ---")
    print(f"Trades totaux   : {len(trades):,}")
    print(f"Période         : {trades.index.min()} -> {trades.index.max()}")
    print(f"Quantiles 0.1%/99.9% : [{q01:+.2f} bps, {q99:+.2f} bps]")
    print("Top 5 écarts ponctuels (ticks) :")
    for ts, row in top_outliers.iterrows():
        print(f"  {ts} | prix={row['price']:.5f} ({row['dev_bps']:+.1f} bps) | vol={row['volume']:.2f} | side={row.get('side', '?')}")

    # Estimation empirique du flux d'ordres (lambda_0)
    span_years = (trades.index.max() - trades.index.min()).total_seconds() / (HOURS_PER_YEAR * 3600.0)
    n_buys = int((trades["side"] == "b").sum()) if "side" in trades.columns else len(trades) // 2
    n_sells = int((trades["side"] == "s").sum()) if "side" in trades.columns else len(trades) // 2
    lambda_total_yr = len(trades) / span_years
    lambda_side_yr = 0.5 * lambda_total_yr
    print("\n--- Flux d'ordres empirique (pour QuotingParams) ---")
    print(f"Durée observée  : {span_years * 365:.1f} jours")
    print(f"Achats / Ventes : {n_buys:,} ({n_buys / len(trades):.1%}) / {n_sells:,} ({n_sells / len(trades):.1%})")
    print(f"Intensité totale: {lambda_total_yr:,.0f} trades/an ({len(trades) / (span_years * 365 * 24):.1f} trades/heure)")
    print(f"lambda_0/côté   : {lambda_side_yr:,.0f} /an | Volume médian: {trades['volume'].median():.1f} EURC")

    # 2) Reconstruction des barres 1h et 15m depuis les trades
    trades_1h = resample_trades(trades, freq="1h").dropna(subset=["close"])
    trades_15m = align_regular_grid(resample_trades(trades, freq="15min"), freq="15min")

    # 3) Fusion Q3 (juil-sept) + Trades 1h (sept-déc) — priorité aux trades sur le chevauchement de septembre
    q3_extra = q3_1h.copy()
    q3_extra["buy_trades"] = np.nan
    q3_extra["sell_trades"] = np.nan
    merged_1h = trades_1h.combine_first(q3_extra)
    merged_1h = align_regular_grid(merged_1h, freq="1h")

    # Vérification de cohérence sur le mois de septembre (chevauchement Q3 vs Trades)
    overlap = q3_1h.index.intersection(trades_1h.index)
    if len(overlap) > 0:
        diff_bps = (np.log(trades_1h.loc[overlap, "close"]) - np.log(q3_1h.loc[overlap, "close"])).abs() * 1e4
        print(f"\nCohérence chevauchement sept. ({len(overlap)} h) : écart médian = {diff_bps.median():.3f} bps, max = {diff_bps.max():.3f} bps")

    # 4) Split chronologique 60% / 40% et diagnostic OU rapide
    split_idx = int(len(merged_1h) * TRAIN_FRACTION)
    train_1h = merged_1h.iloc[:split_idx]
    test_1h = merged_1h.iloc[split_idx:]
    diag = quick_ou_diagnostics(train_1h["log_dev"].to_numpy(), dt_years=1.0 / HOURS_PER_YEAR)

    print("\n--- Série fusionnée 1h (prête pour calibration & backtest) ---")
    print(f"Période complète : {merged_1h.index.min()} -> {merged_1h.index.max()} ({len(merged_1h)} heures)")
    print(f"Heures sans trade (ffill) : {merged_1h['is_filled'].mean():.1%}")
    print(f"Std log-écart 1h : {merged_1h['dev_bps'].std():.2f} bps (min={merged_1h['dev_bps'].min():+.1f}, max={merged_1h['dev_bps'].max():+.1f})")
    print(f"Split In-Sample  : {len(train_1h)} h ({train_1h.index.min().date()} -> {train_1h.index.max().date()})")
    print(f"Split Out-Sample : {len(test_1h)} h ({test_1h.index.min().date()} -> {test_1h.index.max().date()})")
    print(
        f"Diagnostic OU (IS) : kappa={diag['kappa_yr']:.1f}/an | "
        f"demi-vie={diag['half_life_hours']:.1f} h | "
        f"theta={diag['theta_bps']:+.2f} bps | sigma={diag['sigma_bps_yr']:.1f} bps/sqrt(an)"
    )

    # 5) Sauvegarde des jeux propres
    out_1h = OUT_DIR / "eurceur_merged_1h.csv"
    out_15m = OUT_DIR / "eurceur_trades_15m.csv"
    merged_1h.to_csv(out_1h)
    trades_15m.to_csv(out_15m)
    print(f"\nFichiers générés :\n  - {out_1h}\n  - {out_15m}")


if __name__ == "__main__":
    main()