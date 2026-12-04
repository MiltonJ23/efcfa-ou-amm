from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from scipy.signal import lfilter

from efcfa_amm.dynamics import NestedOUParams, NestedOUSimulator


@dataclass(frozen=True)
class KalmanFilterResult:
    """Résultats complets du filtrage sur une série historique S_{0:N-1}."""

    u_hat: np.ndarray            # Espérance conditionnelle E[U_k | S_{0:k}], forme (N,)
    p_var: np.ndarray            # Variance conditionnelle Var(U_k | S_{0:k}), forme (N,)
    innovations: np.ndarray      # Surprises e_k = S_k - E[S_k | S_{0:k-1}], forme (N-1,)
    innovation_vars: np.ndarray  # Variances théoriques F_k = Var(e_k), forme (N-1,)
    gains: np.ndarray            # Gains de Kalman K_k, forme (N-1,)
    log_likelihood: float        # Log-vraisemblance exacte de la série observée


class NestedOUFilter:
    """Filtre de Kalman exact pour le processus d'Ornstein-Uhlenbeck imbriqué."""

    def __init__(self, params: NestedOUParams, dt: float) -> None:
        self.params = params
        self.dt = dt

        simulator = NestedOUSimulator(params)
        self.A_d, self.Q_d = simulator.discretize(dt)
        self.Q_inf = params.stationary_covariance()

        # Extraction des coefficients scalaires de transition et covariance
        self.a11 = float(self.A_d[0, 0])
        self.a12 = float(self.A_d[0, 1])
        self.a22 = float(self.A_d[1, 1])

        self.q11 = float(self.Q_d[0, 0])
        self.q12 = float(self.Q_d[0, 1])
        self.q22 = float(self.Q_d[1, 1])

        # État interne pour le mode streaming (pas à pas)
        self._s_curr: float | None = None
        self._u_hat: float = 0.0
        self._p_var: float = 0.0

    def stationary_initial_state(self, s0: float) -> tuple[float, float, float]:
        """Calcule (u_hat_0, p_0, loglik_0) sous la distribution stationnaire jointe N(0, Q_inf)."""
        var_s0 = float(self.Q_inf[0, 0])
        cov_su0 = float(self.Q_inf[0, 1])
        var_u0 = float(self.Q_inf[1, 1])

        u_hat_0 = (cov_su0 / var_s0) * s0
        p_0 = max(0.0, var_u0 - (cov_su0**2) / var_s0)
        ll_0 = -0.5 * (np.log(2.0 * np.pi) + np.log(var_s0) + (s0**2) / var_s0)
        return u_hat_0, p_0, float(ll_0)

    def reset(
        self,
        s0: float,
        init_stationary: bool = True,
        u0: float = 0.0,
        p0: float = 0.0,
    ) -> tuple[float, float]:
        """Initialise le filtre en mode streaming à l'observation s0."""
        self._s_curr = float(s0)
        if init_stationary:
            self._u_hat, self._p_var, _ = self.stationary_initial_state(self._s_curr)
        else:
            self._u_hat = float(u0)
            self._p_var = float(p0)
        return self._u_hat, self._p_var

    def step(self, s_next: float) -> tuple[float, float, float, float, float]:
        """Met à jour l'estimation à l'arrivée d'un nouveau prix s_next.

        Returns:
            (u_hat_next, p_next, innovation, innovation_var, gain)
        """
        if self._s_curr is None:
            raise RuntimeError("Appelez reset(s0) avant d'exécuter step().")

        s_next = float(s_next)

        # 1. Prédiction
        s_pred = self.a11 * self._s_curr + self.a12 * self._u_hat
        u_pred = self.a22 * self._u_hat
        p_pred = (self.a22**2) * self._p_var + self.q22

        # 2. Innovation et variance de prédiction
        innovation = s_next - s_pred
        f_var = (self.a12**2) * self._p_var + self.q11

        # 3. Gain de Kalman et mise à jour a posteriori
        cov_us = self.a22 * self.a12 * self._p_var + self.q12
        gain = cov_us / f_var

        u_next = u_pred + gain * innovation
        p_next = max(0.0, p_pred - (gain**2) * f_var)

        self._s_curr = s_next
        self._u_hat = u_next
        self._p_var = p_next

        return u_next, p_next, innovation, f_var, gain

    def filter(
            self,
            s_series: np.ndarray,
            init_stationary: bool = True,
            u0: float = 0.0,
            p0: float = 0.0,
    ) -> KalmanFilterResult:
        """Exécute le filtre sur une série temporelle complète S_{0:N-1}."""
        s = np.asarray(s_series, dtype=np.float64)
        if s.ndim != 1 or len(s) < 2:
            raise ValueError("s_series doit être un vecteur 1D d'au moins 2 observations.")

        n = len(s)
        u_hat = np.empty(n, dtype=np.float64)
        p_var = np.empty(n, dtype=np.float64)
        innovations = np.empty(n - 1, dtype=np.float64)
        innovation_vars = np.empty(n - 1, dtype=np.float64)
        gains = np.empty(n - 1, dtype=np.float64)

        if init_stationary:
            u_hat[0], p_var[0], ll = self.stationary_initial_state(s[0])
        else:
            u_hat[0] = float(u0)
            p_var[0] = float(p0)
            ll = 0.0

        a11, a12, a22 = self.a11, self.a12, self.a22
        q11, q12, q22 = self.q11, self.q12, self.q22
        a12_sq = a12 ** 2
        a22_sq = a22 ** 2
        a22_a12 = a22 * a12

        # Phase transitoire jusqu'à convergence de l'équation de Riccati (P_k -> P_inf)
        steady_idx = n - 1
        for k in range(n - 1):
            u_curr = u_hat[k]
            p_curr = p_var[k]

            s_pred = a11 * s[k] + a12 * u_curr
            u_pred = a22 * u_curr
            p_pred = a22_sq * p_curr + q22

            err = s[k + 1] - s_pred
            f_k = a12_sq * p_curr + q11
            k_gain = (a22_a12 * p_curr + q12) / f_k

            u_hat[k + 1] = u_pred + k_gain * err
            p_next = max(0.0, p_pred - (k_gain ** 2) * f_k)
            p_var[k + 1] = p_next

            innovations[k] = err
            innovation_vars[k] = f_k
            gains[k] = k_gain

            if abs(p_next - p_curr) <= 1e-15 * max(1.0, p_next):
                steady_idx = k + 1
                break

        # Phase stationnaire vectorisée en C via lfilter
        if steady_idx < n - 1:
            p_inf = p_var[steady_idx]
            f_inf = a12_sq * p_inf + q11
            k_inf = (a22_a12 * p_inf + q12) / f_inf
            beta = a22 - k_inf * a12

            s_tail = s[steady_idx:]
            b = np.array([k_inf, -k_inf * a11], dtype=np.float64)
            a = np.array([1.0, -beta], dtype=np.float64)
            zi = np.array([u_hat[steady_idx] - k_inf * s_tail[0]], dtype=np.float64)

            u_tail, _ = lfilter(b, a, s_tail, zi=zi)
            u_hat[steady_idx:] = u_tail
            p_var[steady_idx:] = p_inf

            s_preds = a11 * s[steady_idx:-1] + a12 * u_hat[steady_idx:-1]
            innovations[steady_idx:] = s[steady_idx + 1:] - s_preds
            innovation_vars[steady_idx:] = f_inf
            gains[steady_idx:] = k_inf

        ll -= 0.5 * float(
            np.sum(np.log(2.0 * np.pi) + np.log(innovation_vars) + (innovations ** 2) / innovation_vars)
        )

        return KalmanFilterResult(
            u_hat=u_hat,
            p_var=p_var,
            innovations=innovations,
            innovation_vars=innovation_vars,
            gains=gains,
            log_likelihood=ll,
        )