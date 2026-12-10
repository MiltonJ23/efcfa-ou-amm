from __future__ import annotations

from dataclasses import dataclass
from math import ceil, exp, expm1, ldexp, log2
import numpy as np
from scipy.linalg import expm, solve_continuous_lyapunov


@dataclass(frozen=True)
class NestedOUParams:
    """ Paramters for the Ornstein-Uhlenbeck process imbricated (Bergault & Gueant, 2024 )
    .
    Modele continu sur l'ecart relatif S_t = (X_t - peg_rate ) / peg_rate :
    dS_t = -kappa * (S_t - U_t)dt + sigma dWtˆS
    dU_t = -eta * U_t dt + nu dW_tˆU
    avec Corr(dW_tˆS,dW_tˆU) = rho dt
    """

    kappa: float # vitesse de rappel rapide de S_t vers U_t ( anˆ-1)
    eta: float  # vitesse de rappel lente de U_t vers 0 (anˆ-1)
    sigma: float # volatilite court terme du prix observe S_t (anˆ-1/2)
    nu: float # volatilite structurelle de la cible cachee U_t (anˆ-1/2)
    rho: float = 0.0 # correlation instantanee entre les deux browniens
    peg_rate: float = 655.957 # Parite partielle officielle fixe ( 1 EUR = 655,957 )

    def __post_init__(self):
        if self.eta <= 0.0 :
            raise ValueError(f"eta must be strictly positive")
        if self.kappa <= self.eta :
            raise ValueError(f"Identifiability : kappa ({self.kappa})  must be > eta ({self.eta})")
        if self.sigma <= 0.0 :
            raise ValueError(f"sigma must be strictly positive (received {self.sigma}) ")
        if self.nu < 0 :
            raise ValueError(f"nu must be strictly positive or null (received {self.nu}) ")
        if not (-1.0 < self.rho < 1.0):
            raise ValueError(f"rho must be in ]-1;1[ received {self.rho}] ")
        if self.peg_rate <= 0.0 :
            raise ValueError(f"peg_rate must be strictly positive (received {self.peg_rate}) ")

    def to_relative_deviation(self, raw_rate:float | np.ndarray) -> float | np.ndarray:
        """ convert a raw rate of e-FCFA/EURC into relative Ecart S_t Centered on 0."""
        return (raw_rate - self.peg_rate) / self.peg_rate

    def to_raw_rate(self, relative_deviation: float | np.ndarray) -> float | np.ndarray:
        """ convert relative ecart S_t into raw rate e-FCFA/EURC """
        return self.peg_rate * ( 1.0 + relative_deviation )

    def drift_matrix(self) -> np.ndarray:
        """ continuous drift matrix A so dZ_t = A Z_t dt + Sigma dW_t """
        return np.array(
            [
                [-self.kappa, self.kappa],
                [0.0, -self.eta],
            ],
            dtype=np.float64,
        )
    def diffusion_covariance(self) -> np.ndarray:
        """ instant covariance matrix G = Sigma @ Sigmaˆ T """
        cov_su = self.rho * self.sigma * self.nu
        return np.array([
            [self.sigma**2, cov_su],
            [cov_su, self.nu**2],
        ],
        dtype=np.float64,
        )
    def stationary_covariance(self):
        """ theoritical stationary covariance Q_inf solution to A Q_inf + Q_inf  A ˆ T + G = 0 """
        A = self.drift_matrix()
        G = self.diffusion_covariance()
        return solve_continuous_lyapunov(A,-G)

class NestedOUSimulator:
    """ Simulator for NestedOU process """
    def __init__(self, params: NestedOUParams) -> None :
        self.params = params

    def discretize(self,dt:float) -> tuple[np.ndarray,np.ndarray]:
        """Compute the exact transition and innovation covariance over dt."""
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError(f"dt must be finite and strictly positive (received {dt})")

        A = self.params.drift_matrix()
        drift_scale = self.params.kappa * dt
        if not np.isfinite(drift_scale):
            raise ValueError("OU discretization requires finite kappa * dt")

        # Van Loan includes exp(-A * dt), which grows on coarse steps.
        # Compute a short step, then compose two independent steps per doubling.
        doublings = ceil(log2(drift_scale)) if drift_scale > 1.0 else 0
        short_dt = ldexp(dt, -doublings)
        try:
            with np.errstate(over="raise", invalid="raise"):
                M = np.zeros((4, 4), dtype=np.float64)
                M[:2, :2] = -A * short_dt
                M[:2, 2:] = self.params.diffusion_covariance() * short_dt
                M[2:, 2:] = A.T * short_dt
                if not np.all(np.isfinite(M)):
                    raise FloatingPointError

                E = expm(M)
                A_d = E[2:, 2:].T
                Q_d = A_d @ E[:2, 2:]
                if doublings:
                    kappa, eta = self.params.kappa, self.params.eta
                    gap = kappa - eta
                    for level in range(doublings + 1):
                        step_dt = ldexp(dt, level - doublings)
                        slow_decay = exp(-eta * step_dt)
                        # Recompute the transition to avoid amplifying roundoff
                        # in the slow decay when the short step is very small.
                        A_d = np.array([
                            [exp(-kappa * step_dt),
                             slow_decay * (kappa / gap) * -expm1(-gap * step_dt)],
                            [0.0, slow_decay],
                        ])
                        if level < doublings:
                            Q_d = Q_d + A_d @ Q_d @ A_d.T
                Q_d = 0.5 * Q_d + 0.5 * Q_d.T
        except (FloatingPointError, OverflowError) as exc:
            raise ValueError("OU discretization overflowed for the supplied parameters and dt") from exc

        if not (np.all(np.isfinite(A_d)) and np.all(np.isfinite(Q_d))):
            raise ValueError("OU discretization produced a nonfinite transition or covariance")
        return A_d, Q_d

    def simulate(
        self,
        dt: float,
        n_steps: int,
        n_paths: int = 1,
        z0: tuple[float, float] = (0.0, 0.0),
        seed: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Génère n_paths trajectoires de longueur n_steps + 1.

        Returns:
            S_paths: array de forme (n_paths, n_steps + 1) — écart de prix observé.
            U_paths: array de forme (n_paths, n_steps + 1) — cible d'équilibre cachée.
        """
        if n_steps < 1 or n_paths < 1:
            raise ValueError("n_steps et n_paths doivent être >= 1.")

        A_d, Q_d = self.discretize(dt)

        # Racine matricielle via décomposition spectrale (robuste même si nu = 0)
        eigvals, eigvecs = np.linalg.eigh(Q_d)
        sqrt_Q = eigvecs @ np.diag(np.sqrt(np.maximum(eigvals, 0.0)))

        rng = np.random.default_rng(seed)
        std_normals = rng.standard_normal(size=(n_paths, n_steps, 2))
        innovations = std_normals @ sqrt_Q.T

        Z = np.empty((n_paths, n_steps + 1, 2), dtype=np.float64)
        Z[:, 0, 0] = z0[0]
        Z[:, 0, 1] = z0[1]

        A_d_T = A_d.T
        for k in range(n_steps):
            Z[:, k + 1, :] = Z[:, k, :] @ A_d_T + innovations[:, k, :]

        return Z[:, :, 0], Z[:, :, 1]






