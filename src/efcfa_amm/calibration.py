from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter

from efcfa_amm.dynamics import NestedOUParams


@dataclass(frozen=True)
class CalibrationResult:
    """Résultat de l'estimation par Maximum de Vraisemblance (MLE)."""

    params: NestedOUParams       # Paramètres calibrés optimaux
    log_likelihood: float        # Log-vraisemblance maximale atteinte
    aic: float                   # Critère d'information d'Akaike (2k - 2*LL)
    bic: float                   # Critère d'information bayésien (k*ln(N) - 2*LL)
    success: bool                # Statut de convergence de l'optimiseur
    n_iter: int                  # Nombre d'itérations de l'optimiseur
    message: str                 # Message de diagnostic SciPy


class NestedOUCalibrator:
    """Estimateur par Maximum de Vraisemblance (MLE) via filtre de Kalman exact."""

    def __init__(
        self,
        dt: float,
        peg_rate: float = 655.957,
        fixed_rho: float = 0.0,
    ) -> None:
        if dt <= 0.0:
            raise ValueError(f"dt doit être strictement positif (reçu: {dt}).")
        if not (-1.0 < fixed_rho < 1.0):
            raise ValueError(f"fixed_rho doit être dans ]-1, 1[ (reçu: {fixed_rho}).")
        self.dt = float(dt)
        self.peg_rate = float(peg_rate)
        self.fixed_rho = float(fixed_rho)

    def _unpack_theta(self, theta: np.ndarray) -> NestedOUParams:
        eta = float(np.exp(theta[0]))
        kappa = float(eta + np.exp(theta[1]))
        sigma = float(np.exp(theta[2]))
        nu = float(np.exp(theta[3]))

        return NestedOUParams(
            kappa=kappa,
            eta=eta,
            sigma=sigma,
            nu=nu,
            rho=self.fixed_rho,
            peg_rate=self.peg_rate,
        )

    def _pack_params(self, params: NestedOUParams) -> np.ndarray:
        return np.array(
            [
                np.log(params.eta),
                np.log(params.kappa - params.eta),
                np.log(params.sigma),
                np.log(max(params.nu, 1e-7)),
            ],
            dtype=np.float64,
        )

    def _build_initial_candidates(self, s_series: np.ndarray) -> list[np.ndarray]:
        var_s = max(float(np.var(s_series)), 1e-10)
        ds = np.diff(s_series)
        sigma_base = float(np.sqrt(max(np.var(ds) / self.dt, 1e-12)))

        candidates: list[np.ndarray] = []
        for eta_guess in (5.0, 40.0, 200.0):
            for kappa_guess in (150.0, 1_500.0, 8_000.0):
                if kappa_guess <= eta_guess * 2.0:
                    continue
                var_u_guess = max(var_s - (sigma_base**2) / (2.0 * kappa_guess), 0.2 * var_s)
                nu_guess = float(np.sqrt(2.0 * eta_guess * var_u_guess))

                p = NestedOUParams(
                    kappa=kappa_guess,
                    eta=eta_guess,
                    sigma=max(sigma_base, 1e-5),
                    nu=max(nu_guess, 1e-5),
                    rho=self.fixed_rho,
                    peg_rate=self.peg_rate,
                )
                candidates.append(self._pack_params(p))

        return candidates

    def _fast_neg_log_likelihood(self, theta: np.ndarray, s_series: np.ndarray) -> float:
        """Évalue -logL en formules fermées + P_inf analytique + lfilter vectorisé."""
        eta = float(np.exp(theta[0]))
        kappa = float(eta + np.exp(theta[1]))
        sigma = float(np.exp(theta[2]))
        nu = float(np.exp(theta[3]))
        rho = self.fixed_rho
        dt = self.dt

        # Matrice de transition exacte A_d
        a11 = np.exp(-kappa * dt)
        a22 = np.exp(-eta * dt)
        a12 = (kappa / (kappa - eta)) * (a22 - a11)

        # Covariance stationnaire analytique Q_inf
        q_inf_22 = (nu**2) / (2.0 * eta)
        q_inf_12 = (kappa * q_inf_22 + rho * sigma * nu) / (kappa + eta)
        q_inf_11 = (sigma**2) / (2.0 * kappa) + q_inf_12

        # Covariance discrète exacte Q_d = Q_inf - A_d @ Q_inf @ A_d.T
        q22 = q_inf_22 * (1.0 - a22**2)
        q12 = q_inf_12 * (1.0 - a11 * a22) - a12 * a22 * q_inf_22
        q11 = (
            q_inf_11 * (1.0 - a11**2)
            - 2.0 * a11 * a12 * q_inf_12
            - (a12**2) * q_inf_22
        )

        det_q = q11 * q22 - q12**2
        if q11 <= 0.0 or q22 <= 0.0 or q_inf_11 <= 0.0 or det_q <= 0.0:
            return 1e12

        a12_sq = a12**2
        a22_sq = a22**2
        a22_a12 = a22 * a12

        # Solution analytique exacte de l'équation de Riccati discrète (P_inf)
        qb = q11 * (1.0 - a22_sq) - a12_sq * q22 + 2.0 * a22_a12 * q12
        sqrt_disc = np.sqrt(qb * qb + 4.0 * a12_sq * det_q)
        if qb >= 0.0:
            p_inf = (2.0 * det_q) / (qb + sqrt_disc)
        else:
            p_inf = (-qb + sqrt_disc) / (2.0 * a12_sq)

        n = len(s_series)
        u_hat = np.empty(n, dtype=np.float64)
        innovations = np.empty(n - 1, dtype=np.float64)
        innovation_vars = np.empty(n - 1, dtype=np.float64)

        u_hat[0] = (q_inf_12 / q_inf_11) * s_series[0]
        p_curr = max(0.0, q_inf_22 - (q_inf_12**2) / q_inf_11)
        p_tol = 1e-6 * max(p_inf, 1e-18)

        steady_idx = n - 1
        for k in range(n - 1):
            if abs(p_curr - p_inf) <= p_tol:
                steady_idx = k
                break

            u_curr = u_hat[k]
            s_pred = a11 * s_series[k] + a12 * u_curr
            err = s_series[k + 1] - s_pred
            f_k = a12_sq * p_curr + q11
            if f_k <= 0.0:
                return 1e12

            k_gain = (a22_a12 * p_curr + q12) / f_k
            u_hat[k + 1] = a22 * u_curr + k_gain * err
            p_curr = max(0.0, a22_sq * p_curr + q22 - (k_gain**2) * f_k)

            innovations[k] = err
            innovation_vars[k] = f_k

        if steady_idx < n - 1:
            f_inf = a12_sq * p_inf + q11
            k_inf = (a22_a12 * p_inf + q12) / f_inf
            beta = a22 - k_inf * a12

            s_tail = s_series[steady_idx:]
            b = np.array([k_inf, -k_inf * a11], dtype=np.float64)
            a = np.array([1.0, -beta], dtype=np.float64)
            zi = np.array([u_hat[steady_idx] - k_inf * s_tail[0]], dtype=np.float64)

            u_tail, _ = lfilter(b, a, s_tail, zi=zi)
            u_hat[steady_idx:] = u_tail

            s_preds = a11 * s_series[steady_idx:-1] + a12 * u_hat[steady_idx:-1]
            innovations[steady_idx:] = s_series[steady_idx + 1 :] - s_preds
            innovation_vars[steady_idx:] = f_inf

        ll_0 = -0.5 * (np.log(2.0 * np.pi) + np.log(q_inf_11) + (s_series[0] ** 2) / q_inf_11)
        ll_rest = -0.5 * float(
            np.sum(np.log(2.0 * np.pi) + np.log(innovation_vars) + (innovations**2) / innovation_vars)
        )
        total_ll = ll_0 + ll_rest
        return -total_ll if np.isfinite(total_ll) else 1e12

    def fit(
        self,
        s_series: np.ndarray,
        initial_params: NestedOUParams | None = None,
    ) -> CalibrationResult:
        """Estime les paramètres (kappa, eta, sigma, nu) sur la série observée S."""
        s = np.asarray(s_series, dtype=np.float64)
        if s.ndim != 1 or len(s) < 20:
            raise ValueError("s_series doit contenir au moins 20 observations 1D.")

        bounds = [
            (-6.0, 7.0),  # ln(eta) : jusqu'à ~1 096 /an
            (-3.0, 11.5),  # ln(kappa - eta) : jusqu'à ~98 700 /an (demi-vie ~4 min)
            (-14.0, 2.0),  # ln(sigma)
            (-14.0, 2.0),  # ln(nu)
        ]

        candidates = self._build_initial_candidates(s)
        if initial_params is not None:
            candidates.insert(0, self._pack_params(initial_params))

        best_opt = None
        for start_theta in candidates:
            opt = minimize(
                fun=self._fast_neg_log_likelihood,
                x0=start_theta,
                args=(s,),
                method="L-BFGS-B",
                bounds=bounds,
                options={"ftol": 1e-11, "gtol": 1e-7, "maxiter": 300},
            )
            if best_opt is None or opt.fun < best_opt.fun:
                best_opt = opt

        assert best_opt is not None
        fitted_params = self._unpack_theta(best_opt.x)
        max_ll = float(-best_opt.fun)
        k_params = 4
        n_obs = len(s)

        return CalibrationResult(
            params=fitted_params,
            log_likelihood=max_ll,
            aic=float(2.0 * k_params - 2.0 * max_ll),
            bic=float(k_params * np.log(n_obs) - 2.0 * max_ll),
            success=bool(best_opt.success),
            n_iter=int(best_opt.nit),
            message=str(best_opt.message),
        )