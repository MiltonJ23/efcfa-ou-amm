from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.integrate import solve_ivp

from efcfa_amm.dynamics import NestedOUParams


@dataclass(frozen=True)
class QuotingParams:
    """Paramètres économiques et de microstructure de l'AMM."""

    gamma: float                 # Aversion au risque d'inventaire (gamma > 0)
    arrival_rate: float          # Intensité de base A des ordres au mid (ordres / an)
    kappa_intensity: float       # Sensibilité k du flux d'ordres au spread (1 / unité de S)
    trade_size: float = 1.0      # Taille de référence Delta_q d'une transaction
    max_inventory: float = 20.0  # Borne absolue d'inventaire Q_max
    terminal_penalty: float = 0.0  # Pénalité quadratique terminale alpha_term (horizon fini)
    min_half_spread: float = 0.0   # Plancher optionnel sur le demi-spread (ex: frais de protocole)

    def __post_init__(self) -> None:
        if self.gamma <= 0.0:
            raise ValueError(f"gamma doit être > 0 (reçu: {self.gamma}).")
        if self.arrival_rate <= 0.0:
            raise ValueError(f"arrival_rate doit être > 0 (reçu: {self.arrival_rate}).")
        if self.kappa_intensity <= 0.0:
            raise ValueError(f"kappa_intensity doit être > 0 (reçu: {self.kappa_intensity}).")
        if self.trade_size <= 0.0:
            raise ValueError(f"trade_size doit être > 0 (reçu: {self.trade_size}).")
        if self.max_inventory <= 0.0:
            raise ValueError(f"max_inventory doit être > 0 (reçu: {self.max_inventory}).")
        if self.terminal_penalty < 0.0:
            raise ValueError(f"terminal_penalty doit être >= 0 (reçu: {self.terminal_penalty}).")
        if self.min_half_spread < 0.0:
            raise ValueError(f"min_half_spread doit être >= 0 (reçu: {self.min_half_spread}).")


@dataclass(frozen=True)
class RiccatiSolution:
    """Coefficients du système de Riccati (stationnaire ou profil sur horizon fini)."""

    a_q: float                      # Coefficient quadratique d'inventaire A_q
    b_s: float                      # Sensibilité au prix spot S_t
    b_u: float                      # Sensibilité à la parité latente filtrée U_hat_t
    omega: float                    # Vitesse caractéristique sqrt(4 * eta_0 * phi)
    horizon: float | None = None    # None si régime stationnaire infini
    tau_grid: np.ndarray | None = None
    a_q_path: np.ndarray | None = None
    b_s_path: np.ndarray | None = None
    b_u_path: np.ndarray | None = None

    @property
    def reservation_weights(self) -> tuple[float, float, float]:
        """Poids (w_S, w_U, w_peg) du prix de réservation dans l'espace normalisé."""
        w_s = 1.0 - self.b_s
        w_u = -self.b_u
        w_peg = self.b_s + self.b_u
        return (float(w_s), float(w_u), float(w_peg))


@dataclass(frozen=True)
class Quote:
    """Cotation Bid/Ask produite par l'AMM à un instant donné."""

    mid_s: float            # Spot normalisé observé S_t
    reservation_s: float    # Prix de réservation r_t (normalisé)
    bid_s: float            # Prix Bid normalisé (-inf si côté désactivé)
    ask_s: float            # Prix Ask normalisé (+inf si côté désactivé)
    delta_bid: float        # Écart Bid : S_t - S_t^b (+inf si désactivé)
    delta_ask: float        # Écart Ask : S_t^a - S_t (+inf si désactivé)
    half_spread: float      # Demi-spread intrinsèque (1/k + A_q * z)
    skew: float             # Décalage du prix de réservation : r_t - S_t
    bid_rate: float         # Taux Bid en XOF/EUR (0.0 si désactivé)
    ask_rate: float         # Taux Ask en XOF/EUR (+inf si désactivé)
    bid_active: bool        # False si l'achat ferait dépasser +Q_max
    ask_active: bool        # False si la vente ferait passer sous -Q_max

    @property
    def total_spread_bps(self) -> float:
        """Spread total Bid-Ask en points de base (1 bps = 1e-4)."""
        if not (self.bid_active and self.ask_active):
            return float("inf")
        return float((self.delta_bid + self.delta_ask) * 1e4)


class OptimalQuotingPolicy:
    """Politique optimale de market making pour un processus OU imbriqué filtré."""

    def __init__(
        self,
        dynamics_params: NestedOUParams,
        quoting_params: QuotingParams,
    ) -> None:
        self.dynamics = dynamics_params
        self.qp = quoting_params

        # Constantes structurelles de l'équation de Riccati
        self.phi = 0.5 * self.qp.gamma * (self.dynamics.sigma**2)
        self.eta0 = (
            self.qp.arrival_rate * self.qp.kappa_intensity * self.qp.trade_size
        ) / np.e
        self.omega = float(np.sqrt(4.0 * self.eta0 * self.phi))

        self._stationary_solution = self.solve_stationary()
        self._cached_ode_horizon: float | None = None
        self._cached_ode_sol = None

    @property
    def stationary_solution(self) -> RiccatiSolution:
        """Retourne la solution stationnaire analytique (horizon infini)."""
        return self._stationary_solution

    def solve_stationary(self) -> RiccatiSolution:
        """Calcule la solution analytique exacte du système de Riccati (T -> inf)."""
        kappa = self.dynamics.kappa
        eta = self.dynamics.eta
        omega = self.omega

        a_q_star = float(np.sqrt(self.phi / (4.0 * self.eta0)))
        b_s_star = float(kappa / (kappa + omega))
        b_u_star = float(-(kappa * omega) / ((kappa + omega) * (eta + omega)))

        return RiccatiSolution(
            a_q=a_q_star,
            b_s=b_s_star,
            b_u=b_u_star,
            omega=omega,
            horizon=None,
        )

    def analytical_a_q(self, tau: float | np.ndarray) -> float | np.ndarray:
        """Solution analytique fermée de A_q(tau) pour un temps restant tau = T - t."""
        a_star = self._stationary_solution.a_q
        alpha = self.qp.terminal_penalty
        th = np.tanh(self.omega * tau)
        res = a_star * (alpha + a_star * th) / (a_star + alpha * th)
        return float(res) if np.isscalar(tau) else res

    def solve_finite_horizon(
        self,
        horizon: float,
        n_points: int = 200,
    ) -> RiccatiSolution:
        """Résout numériquement le système EDO de Riccati sur tau in [0, horizon]."""
        if horizon <= 0.0:
            raise ValueError(f"horizon doit être > 0 (reçu: {horizon}).")
        if n_points < 2:
            raise ValueError(f"n_points doit être >= 2 (reçu: {n_points}).")

        kappa = self.dynamics.kappa
        eta = self.dynamics.eta
        phi = self.phi
        four_eta0 = 4.0 * self.eta0

        def ode_rhs(_tau: float, y: np.ndarray) -> np.ndarray:
            a_q, b_s, b_u = float(y[0]), float(y[1]), float(y[2])
            rate = four_eta0 * a_q
            return np.array(
                [
                    phi - rate * a_q,
                    -(kappa + rate) * b_s + kappa,
                    kappa * b_s - (eta + rate) * b_u - kappa,
                ],
                dtype=np.float64,
            )

        y0 = np.array([self.qp.terminal_penalty, 0.0, 0.0], dtype=np.float64)
        tau_grid = np.linspace(0.0, float(horizon), n_points)

        sol = solve_ivp(
            fun=ode_rhs,
            t_span=(0.0, float(horizon)),
            y0=y0,
            method="Radau",
            t_eval=tau_grid,
            dense_output=True,
            rtol=1e-10,
            atol=1e-12,
        )
        if not sol.success:
            raise RuntimeError(f"Échec de résolution de l'EDO de Riccati : {sol.message}")

        self._cached_ode_horizon = float(horizon)
        self._cached_ode_sol = sol.sol

        return RiccatiSolution(
            a_q=float(sol.y[0, -1]),
            b_s=float(sol.y[1, -1]),
            b_u=float(sol.y[2, -1]),
            omega=self.omega,
            horizon=float(horizon),
            tau_grid=tau_grid,
            a_q_path=sol.y[0].copy(),
            b_s_path=sol.y[1].copy(),
            b_u_path=sol.y[2].copy(),
        )

    def coefficients(self, time_to_horizon: float | None = None) -> tuple[float, float, float]:
        """Retourne (A_q, B_s, B_u) en régime stationnaire ou pour un temps restant tau."""
        if time_to_horizon is None:
            sol = self._stationary_solution
            return (sol.a_q, sol.b_s, sol.b_u)

        tau = float(time_to_horizon)
        if tau < 0.0:
            raise ValueError(f"time_to_horizon doit être >= 0 (reçu: {tau}).")
        if tau == 0.0:
            return (self.qp.terminal_penalty, 0.0, 0.0)

        if self._cached_ode_sol is None or (
            self._cached_ode_horizon is not None and tau > self._cached_ode_horizon
        ):
            self.solve_finite_horizon(horizon=max(tau, 1.0))

        vals = self._cached_ode_sol(tau)
        return (float(vals[0]), float(vals[1]), float(vals[2]))

    def arrival_intensities(self, delta_bid: float, delta_ask: float) -> tuple[float, float]:
        """Calcule les intensités d'exécution (Lambda^b, Lambda^a) pour des écarts donnés."""
        a = self.qp.arrival_rate
        k = self.qp.kappa_intensity
        lam_b = 0.0 if np.isinf(delta_bid) else float(a * np.exp(-k * delta_bid))
        lam_a = 0.0 if np.isinf(delta_ask) else float(a * np.exp(-k * delta_ask))
        return (lam_b, lam_a)

    def _build_quote(
        self,
        s: float,
        u_hat: float,
        inventory: float,
        a_q: float,
        b_s: float,
        b_u: float,
        trade_size: float | None = None,
    ) -> Quote:
        z = self.qp.trade_size if trade_size is None else float(trade_size)
        if z <= 0.0:
            raise ValueError(f"trade_size doit être > 0 (reçu: {z}).")

        s_val = float(s)
        u_val = float(u_hat)
        q_val = float(inventory)

        # Décalage du prix de réservation : r_t = S_t - (2*A_q*q + B_s*S + B_u*U_hat)
        skew = -(2.0 * a_q * q_val + b_s * s_val + b_u * u_val)
        reservation_s = s_val + skew

        # Demi-spread optimal (avec plancher optionnel)
        raw_half_spread = (1.0 / self.qp.kappa_intensity) + a_q * z
        half_spread = max(raw_half_spread, self.qp.min_half_spread)

        # Contrôle strict des bornes d'inventaire [-Q_max, +Q_max]
        eps = 1e-12
        bid_active = (q_val + z) <= (self.qp.max_inventory + eps)
        ask_active = (q_val - z) >= (-self.qp.max_inventory - eps)

        peg = self.dynamics.peg_rate

        if bid_active:
            bid_s = reservation_s - half_spread
            delta_bid = s_val - bid_s
            bid_rate = peg * (1.0 + bid_s)
        else:
            bid_s = -np.inf
            delta_bid = np.inf
            bid_rate = 0.0

        if ask_active:
            ask_s = reservation_s + half_spread
            delta_ask = ask_s - s_val
            ask_rate = peg * (1.0 + ask_s)
        else:
            ask_s = np.inf
            delta_ask = np.inf
            ask_rate = np.inf

        return Quote(
            mid_s=s_val,
            reservation_s=reservation_s,
            bid_s=bid_s,
            ask_s=ask_s,
            delta_bid=delta_bid,
            delta_ask=delta_ask,
            half_spread=half_spread,
            skew=skew,
            bid_rate=bid_rate,
            ask_rate=ask_rate,
            bid_active=bid_active,
            ask_active=ask_active,
        )

    def quote(
        self,
        s: float,
        u_hat: float,
        inventory: float,
        time_to_horizon: float | None = None,
        trade_size: float | None = None,
    ) -> Quote:
        """Calcule la cotation optimale Bid/Ask connaissant (S_t, U_hat_t, q_t)."""
        a_q, b_s, b_u = self.coefficients(time_to_horizon)
        return self._build_quote(s, u_hat, inventory, a_q, b_s, b_u, trade_size)

    def naive_avellaneda_stoikov_quote(
        self,
        s: float,
        inventory: float,
        time_to_horizon: float | None = None,
        trade_size: float | None = None,
    ) -> Quote:
        """Cotation de référence Avellaneda-Stoikov (ignore le rappel vers U_hat_t : B_s=B_u=0)."""
        a_q, _, _ = self.coefficients(time_to_horizon)
        return self._build_quote(s, 0.0, inventory, a_q, 0.0, 0.0, trade_size)