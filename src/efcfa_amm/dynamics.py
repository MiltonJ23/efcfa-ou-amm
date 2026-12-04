from __future__ import annotations

from dataclasses import dataclass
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
        """ Compute the exacts matrixes (A_d,Q_d) on step dt through Van Loan method

         Z_{k+1} = A_d @ Z_k + eps_k, eps_k ~ N(0, Q_d)"""
        if dt <= 0.0 :
            raise ValueError(f"dt must be strictly positive (received {dt}) ")

        A = self.params.drift_matrix()
        G = self.params.diffusion_covariance()

        # let's build the Van Loan Matrix
        M = np.zeros((4, 4), dtype=np.float64)
        M[:2, :2] = -A
        M[:2, 2:] = G
        M[2:, 2:] = A.T

        E = expm(M * dt)
        A_d = E[2:, 2:].T
        Q_d = A_d @ E[:2, 2:]

        Q_d = 0.5 * (Q_d + Q_d.T)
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






