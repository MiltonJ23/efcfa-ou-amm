from __future__ import annotations

from dataclasses import dataclass
from math import exp, inf, isfinite, log, log1p
from typing import Literal
import numpy as np

from efcfa_amm.dynamics import NestedOUSimulator
from efcfa_amm.kalman import NestedOUFilter
from efcfa_amm.quoting_policy import OptimalQuotingPolicy


StrategyName = Literal["kalman_ou", "naive_as", "fixed_spread"]
ALL_STRATEGIES: tuple[StrategyName, ...] = ("kalman_ou", "naive_as", "fixed_spread")


@dataclass(frozen=True)
class BacktestResult:
    """Résultat détaillé d'une stratégie AMM sur une trajectoire unique (réelle ou simulée)."""

    strategy: StrategyName
    dt: float
    s_path: np.ndarray
    u_hat_path: np.ndarray
    inventory_path: np.ndarray
    cash_path: np.ndarray
    wealth_path: np.ndarray          # PnL Mark-to-Market cumulé (unités normalisées)
    final_pnl: float                 # PnL final normalisé
    final_pnl_xof: float             # PnL final en XOF par unité de notionnel EUR
    sharpe_ratio: float              # Ratio de Sharpe annualisé sur les incréments de PnL
    max_drawdown: float              # Drawdown additif maximal (>= 0)
    rms_inventory: float             # Écart quadratique moyen d'inventaire sqrt(E[q^2])
    max_abs_inventory: float         # Inventaire maximal atteint en valeur absolue
    n_buys: int                      # Nombre d'exécutions au Bid (AMM achète)
    n_sells: int                     # Nombre d'exécutions à l'Ask (AMM vend)

    @property
    def n_trades(self) -> int:
        return self.n_buys + self.n_sells


@dataclass(frozen=True)
class StrategySummary:
    """Statistiques agrégées d'une stratégie sur un ensemble de trajectoires Monte-Carlo."""

    strategy: StrategyName
    n_paths: int
    mean_pnl: float
    std_pnl: float
    median_pnl: float
    mean_pnl_xof: float
    cross_path_sharpe: float         # mean_pnl / std_pnl sur l'horizon
    mean_step_sharpe: float          # Moyenne des ratios de Sharpe intra-trajectoire
    mean_variance_utility: float     # E[W_T] - 0.5 * gamma * Var(W_T)
    mean_max_drawdown: float
    mean_rms_inventory: float
    mean_trades: float
    pnl_distribution: np.ndarray


@dataclass(frozen=True)
class MonteCarloComparison:
    """Comparaison complète des stratégies AMM sur trajectoires et flux appariés."""

    summaries: dict[StrategyName, StrategySummary]
    win_rate_vs_naive_as: float      # Part des scénarios où kalman_ou > naive_as
    win_rate_vs_fixed_spread: float  # Part des scénarios où kalman_ou > fixed_spread

    def format_table(self) -> str:
        """Retourne un tableau synthétique lisible dans un terminal ou un rapport."""
        header = (
            f"{'Stratégie':<14} | {'PnL moy (XOF)':>13} | {'Écart-type':>10} | "
            f"{'Sharpe MC':>9} | {'RMS Inv':>8} | {'Max DD':>9} | {'Trades':>7}"
        )
        sep = "-" * len(header)
        rows = [header, sep]
        for name in ALL_STRATEGIES:
            if name not in self.summaries:
                continue
            s = self.summaries[name]
            rows.append(
                f"{name:<14} | {s.mean_pnl_xof:>13.4f} | {s.std_pnl:>10.5f} | "
                f"{s.cross_path_sharpe:>9.2f} | {s.mean_rms_inventory:>8.2f} | "
                f"{s.mean_max_drawdown:>9.5f} | {s.mean_trades:>7.1f}"
            )
        return "\n".join(rows)


def _log_arrival_wait(draw: float, delta: float, log_rate: float, kappa: float) -> float:
    """Log of an exponential waiting time at intensity A * exp(-kappa * delta)."""
    if not isfinite(delta) or draw >= 1.0:
        return inf
    if draw == 0.0:
        return -inf
    return log(-log1p(-draw)) - log_rate + kappa * delta


def _compute_max_drawdown(wealth_path: np.ndarray) -> float:
    running_max = np.maximum.accumulate(wealth_path)
    drawdowns = running_max - wealth_path
    return float(np.max(drawdowns))


class AMMBacktester:
    """Moteur de backtest historique (séries réelles) et Monte-Carlo pour l'AMM e-FCFA."""

    def __init__(
        self,
        policy: OptimalQuotingPolicy,
        fixed_half_spread: float | None = None,
        use_finite_horizon: bool = False,
    ) -> None:
        self.policy = policy
        self.use_finite_horizon = bool(use_finite_horizon)

        if fixed_half_spread is None:
            # Même demi-spread d'équilibre que la politique optimale (comparaison équitable)
            self.fixed_half_spread = self.policy.quote(0.0, 0.0, 0.0).half_spread
        else:
            if fixed_half_spread <= 0.0:
                raise ValueError(f"fixed_half_spread doit être > 0 (reçu: {fixed_half_spread}).")
            self.fixed_half_spread = float(fixed_half_spread)

    def _resolve_riccati_arrays(
        self,
        n_intervals: int,
        dt: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pré-calcule (A_q, B_s, B_u) pour chaque instant t = 0 .. n_intervals - 1."""
        if not self.use_finite_horizon:
            sol = self.policy.stationary_solution
            return (
                np.full(n_intervals, sol.a_q, dtype=np.float64),
                np.full(n_intervals, sol.b_s, dtype=np.float64),
                np.full(n_intervals, sol.b_u, dtype=np.float64),
            )

        horizon = n_intervals * dt
        self.policy.solve_finite_horizon(horizon=horizon)
        a_q_arr = np.empty(n_intervals, dtype=np.float64)
        b_s_arr = np.empty(n_intervals, dtype=np.float64)
        b_u_arr = np.empty(n_intervals, dtype=np.float64)
        for t in range(n_intervals):
            tau = (n_intervals - t) * dt
            a_q_arr[t], b_s_arr[t], b_u_arr[t] = self.policy.coefficients(tau)
        return a_q_arr, b_s_arr, b_u_arr

    def _validate_initial_inventory(self, initial_inventory: float) -> float:
        q = float(initial_inventory)
        if not isfinite(q) or abs(q) > self.policy.qp.max_inventory:
            raise ValueError("initial_inventory must be finite and within max_inventory bounds")
        return q

    def run_on_series(
        self,
        s_series: np.ndarray,
        dt: float,
        strategy: StrategyName = "kalman_ou",
        seed: int | None = 42,
        initial_inventory: float = 0.0,
        u_hat_override: np.ndarray | None = None,
        uniform_draws: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> BacktestResult:
        """Backtest with causal quotes and exponential arrival clocks.

        An optional uniform_draws pair supplies the first race in each interval;
        seed controls subsequent races. Quotes are refreshed after each fill.
        """
        q = self._validate_initial_inventory(initial_inventory)
        s = np.asarray(s_series, dtype=np.float64)
        if s.ndim != 1 or len(s) < 2:
            raise ValueError("s_series doit être un vecteur 1D d'au moins 2 points.")
        if not isfinite(dt) or dt <= 0.0:
            raise ValueError(f"dt must be finite and positive (received {dt}).")
        if strategy not in ALL_STRATEGIES:
            raise ValueError(f"Stratégie inconnue : {strategy}. Attendu : {ALL_STRATEGIES}.")

        n_points = len(s)
        n_intervals = n_points - 1

        # Filtrage causal de U_t (aucun biais de look-ahead : U_hat[t] dépend uniquement de S_0..S_t)
        if u_hat_override is not None:
            u_hat = np.asarray(u_hat_override, dtype=np.float64)
            if u_hat.shape != s.shape:
                raise ValueError("u_hat_override doit avoir la même forme que s_series.")
        elif strategy == "kalman_ou":
            u_hat = NestedOUFilter(self.policy.dynamics, dt).filter(s).u_hat
        else:
            u_hat = np.zeros_like(s)

        first_seed, continuation_seed = np.random.SeedSequence(seed).spawn(2)
        if uniform_draws is None:
            rng = np.random.default_rng(first_seed)
            u_bid = rng.random(n_intervals)
            u_ask = rng.random(n_intervals)
        else:
            u_bid, u_ask = uniform_draws
            if len(u_bid) != n_intervals or len(u_ask) != n_intervals:
                raise ValueError("uniform_draws doit avoir une longueur égale à len(s_series) - 1.")

        # Independent interval streams keep later draws paired across strategies
        # even if they execute different numbers of fills in an earlier interval.
        interval_seeds = np.random.default_rng(continuation_seed).integers(
            0, 2**64, size=n_intervals, dtype=np.uint64
        )
        a_q_arr, b_s_arr, b_u_arr = self._resolve_riccati_arrays(n_intervals, dt)

        qp = self.policy.qp
        z = qp.trade_size
        q_max = qp.max_inventory
        log_rate = log(qp.arrival_rate)
        k_int = qp.kappa_intensity
        inv_k = 1.0 / k_int
        min_hs = qp.min_half_spread
        fixed_hs = self.fixed_half_spread
        eps = 1e-12

        inventory_path = np.empty(n_points, dtype=np.float64)
        cash_path = np.empty(n_points, dtype=np.float64)
        wealth_path = np.empty(n_points, dtype=np.float64)

        # Cash initial calé pour démarrer avec un PnL Mark-to-Market nul à t = 0
        cash = -q * float(s[0])

        inventory_path[0] = q
        cash_path[0] = cash
        wealth_path[0] = 0.0

        n_buys = 0
        n_sells = 0

        log_dt = log(dt)
        for t in range(n_intervals):
            s_t = float(s[t])
            # Only inventory changes within the interval: hold the observed
            # state and the time-dependent policy coefficients at their left endpoint.
            a_q = float(a_q_arr[t]) if strategy != "fixed_spread" else 0.0
            fair_s = s_t
            if strategy == "kalman_ou":
                fair_s -= float(b_s_arr[t]) * s_t + float(b_u_arr[t]) * float(u_hat[t])
            half_spread = fixed_hs if strategy == "fixed_spread" else max(inv_k + a_q * z, min_hs)

            remaining = dt
            log_remaining = log_dt
            draw_bid, draw_ask = float(u_bid[t]), float(u_ask[t])
            interval_rng = None
            while True:
                reservation_s = fair_s - 2.0 * a_q * q
                bid_s = reservation_s - half_spread
                ask_s = reservation_s + half_spread
                bid_wait = (
                    _log_arrival_wait(draw_bid, s_t - bid_s, log_rate, k_int)
                    if q + z <= q_max + eps else inf
                )
                ask_wait = (
                    _log_arrival_wait(draw_ask, ask_s - s_t, log_rate, k_int)
                    if q - z >= -q_max - eps else inf
                )
                log_wait = min(bid_wait, ask_wait)
                if log_wait >= log_remaining:
                    break
                next_remaining = remaining - exp(log_wait)
                if interval_rng is not None and next_remaining == remaining:
                    raise ValueError("Arrival intensity is too high to advance execution time")
                remaining = next_remaining

                if bid_wait <= ask_wait:
                    q += z
                    cash -= z * bid_s
                    n_buys += 1
                else:
                    q -= z
                    cash += z * ask_s
                    n_sells += 1

                if remaining <= 0.0:
                    break
                # Exponential clocks are memoryless; restart them at the new quotes.
                if interval_rng is None:
                    interval_rng = np.random.default_rng(interval_seeds[t])
                draw_bid, draw_ask = interval_rng.random(2)
                log_remaining = log(remaining)

            inventory_path[t + 1] = q
            cash_path[t + 1] = cash
            wealth_path[t + 1] = cash + q * float(s[t + 1])

        dw = np.diff(wealth_path)
        dw_std = float(np.std(dw, ddof=1)) if len(dw) > 1 else 0.0
        sharpe = (float(np.mean(dw)) / dw_std) * float(np.sqrt(1.0 / dt)) if dw_std > 1e-15 else 0.0

        final_pnl = float(wealth_path[-1])
        return BacktestResult(
            strategy=strategy,
            dt=dt,
            s_path=s,
            u_hat_path=u_hat,
            inventory_path=inventory_path,
            cash_path=cash_path,
            wealth_path=wealth_path,
            final_pnl=final_pnl,
            final_pnl_xof=final_pnl * self.policy.dynamics.peg_rate,
            sharpe_ratio=sharpe,
            max_drawdown=_compute_max_drawdown(wealth_path),
            rms_inventory=float(np.sqrt(np.mean(inventory_path**2))),
            max_abs_inventory=float(np.max(np.abs(inventory_path))),
            n_buys=n_buys,
            n_sells=n_sells,
        )

    def compare_on_series(
        self,
        s_series: np.ndarray,
        dt: float,
        seed: int = 42,
        initial_inventory: float = 0.0,
    ) -> dict[StrategyName, BacktestResult]:
        """Compare les 3 stratégies sur une même série (ex: historique réel EURC) avec flux appariés."""
        initial_inventory = self._validate_initial_inventory(initial_inventory)
        s = np.asarray(s_series, dtype=np.float64)
        n_intervals = len(s) - 1
        rng = np.random.default_rng(seed)
        draws = (rng.random(n_intervals), rng.random(n_intervals))
        u_hat = NestedOUFilter(self.policy.dynamics, dt).filter(s).u_hat

        return {
            name: self.run_on_series(
                s_series=s,
                dt=dt,
                strategy=name,
                seed=seed,
                initial_inventory=initial_inventory,
                u_hat_override=u_hat if name == "kalman_ou" else None,
                uniform_draws=draws,
            )
            for name in ALL_STRATEGIES
        }

    def run_monte_carlo(
        self,
        dt: float,
        n_steps: int,
        n_paths: int = 100,
        seed: int = 42,
        strategies: tuple[StrategyName, ...] = ALL_STRATEGIES,
    ) -> MonteCarloComparison:
        """Compare les stratégies en Monte-Carlo avec trajectoires et tirages appariés (CRN)."""
        if n_paths < 1:
            raise ValueError(f"n_paths doit être >= 1 (reçu: {n_paths}).")
        if n_steps < 2:
            raise ValueError(f"n_steps doit être >= 2 (reçu: {n_steps}).")

        sim = NestedOUSimulator(self.policy.dynamics)
        s_paths, _ = sim.simulate(dt=dt, n_steps=n_steps, n_paths=n_paths, seed=seed)

        rng = np.random.default_rng(seed + 10_000)
        u_bids = rng.random((n_paths, n_steps))
        u_asks = rng.random((n_paths, n_steps))
        continuation_seeds = rng.integers(0, 2**64, size=n_paths, dtype=np.uint64)

        kalman_filter = NestedOUFilter(self.policy.dynamics, dt)
        per_strategy_results: dict[StrategyName, list[BacktestResult]] = {
            name: [] for name in strategies
        }

        for i in range(n_paths):
            s_i = s_paths[i]
            draws_i = (u_bids[i], u_asks[i])
            u_hat_i = kalman_filter.filter(s_i).u_hat if "kalman_ou" in strategies else None

            for name in strategies:
                res = self.run_on_series(
                    s_series=s_i,
                    dt=dt,
                    strategy=name,
                    seed=int(continuation_seeds[i]),
                    u_hat_override=u_hat_i if name == "kalman_ou" else None,
                    uniform_draws=draws_i,
                )
                per_strategy_results[name].append(res)

        gamma = self.policy.qp.gamma
        peg = self.policy.dynamics.peg_rate
        summaries: dict[StrategyName, StrategySummary] = {}

        for name, res_list in per_strategy_results.items():
            pnls = np.array([r.final_pnl for r in res_list], dtype=np.float64)
            mean_pnl = float(np.mean(pnls))
            std_pnl = float(np.std(pnls, ddof=1)) if n_paths > 1 else 0.0
            var_pnl = float(np.var(pnls, ddof=1)) if n_paths > 1 else 0.0

            summaries[name] = StrategySummary(
                strategy=name,
                n_paths=n_paths,
                mean_pnl=mean_pnl,
                std_pnl=std_pnl,
                median_pnl=float(np.median(pnls)),
                mean_pnl_xof=mean_pnl * peg,
                cross_path_sharpe=(mean_pnl / std_pnl) if std_pnl > 1e-15 else 0.0,
                mean_step_sharpe=float(np.mean([r.sharpe_ratio for r in res_list])),
                mean_variance_utility=mean_pnl - 0.5 * gamma * var_pnl,
                mean_max_drawdown=float(np.mean([r.max_drawdown for r in res_list])),
                mean_rms_inventory=float(np.mean([r.rms_inventory for r in res_list])),
                mean_trades=float(np.mean([r.n_trades for r in res_list])),
                pnl_distribution=pnls,
            )

        win_vs_as = 0.0
        if "kalman_ou" in summaries and "naive_as" in summaries:
            win_vs_as = float(
                np.mean(
                    summaries["kalman_ou"].pnl_distribution
                    > summaries["naive_as"].pnl_distribution
                )
            )

        win_vs_fixed = 0.0
        if "kalman_ou" in summaries and "fixed_spread" in summaries:
            win_vs_fixed = float(
                np.mean(
                    summaries["kalman_ou"].pnl_distribution
                    > summaries["fixed_spread"].pnl_distribution
                )
            )

        return MonteCarloComparison(
            summaries=summaries,
            win_rate_vs_naive_as=win_vs_as,
            win_rate_vs_fixed_spread=win_vs_fixed,
        )