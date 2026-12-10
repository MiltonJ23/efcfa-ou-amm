# e-FCFA Optimal Automated Market Maker

Implémentation en Python du modèle de tenue de marché pour actifs à parité fixe (*Automated Market Making: the case of Pegged Assets*, Bergault, Bertucci, Bouba, Guéant & Guilbert, 2024) appliqué à la paire **e-FCFA / e-EUR**.

## Architecture
- `dynamics.py` : Discrétisation exacte du processus d'Ornstein-Uhlenbeck imbriqué.
- `kalman.py` : Filtrage stochastique de la cible latente $U_t$.
- `calibration.py` : Estimation des paramètres par maximum de vraisemblance (MLE).
- `quoting_policy.py` : Calcul des spreads optimaux Bid/Ask.
- `backtest.py` : Simulation événementielle Monte-Carlo et tests de stress CEMAC.