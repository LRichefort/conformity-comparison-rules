"""Example 2(iii): congestion and the marginal effect.

Three-agent star with center 2 (beta_2 = 2), alpha = (5, 2.3, 1). By Proposition 5,
(1+gamma) K (Q*)'(0) = Lambda = L + w_2, with
    L   = (alpha_bar_2 - alpha_2) + (alpha_2 - alpha_1) + (alpha_2 - alpha_3),
    w_2 = M_2(alpha_1 - d0, alpha_3 - d0) - mean(alpha_1 - d0, alpha_3 - d0),
    d0  = gamma * n * alpha_bar / K.
Expected: Lambda(0) = -0.094, Lambda(0.1) = +0.022, sign change at gamma* ~ 0.078,
c = 2.65 < alpha_bar = 2.77, admissible range gamma < 1/8.
"""
import numpy as np
from scipy.optimize import brentq

alpha = np.array([5.0, 2.3, 1.0])         # agents 1, 2 (center), 3
n = 3
beta = 2.0


def Lam(gamma):
    K = 1 + gamma * (n + 1)
    d0 = gamma * n * alpha.mean() / K
    x = alpha[[0, 2]] - d0                # net marginal benefits of the center's neighbors
    L = (x.mean() + d0 - alpha[1]) + (alpha[1] - alpha[0]) + (alpha[1] - alpha[2])
    w = np.mean(x ** beta) ** (1 / beta) - x.mean()
    return L + w


a = lambda g: (1 + 2 * g) * alpha.min() - g * (n - 1) * alpha.max()     # = 1 - 8 gamma
g_star = brentq(Lam, 0, 0.12)
c = (2 * alpha[1] + alpha[0] + alpha[2]) / 4          # degree-weighted average (center has degree 2)
print(f"a(gamma) = {a(0.0):.3f} at gamma = 0 and {a(1/8):.3f} at gamma = 1/8, so a > 0 iff gamma < 1/8")
print(f"Lambda(0) = {Lam(0):.3f}, Lambda(0.1) = {Lam(0.1):.3f}, gamma* = {g_star:.4f}")
print(f"c = {c:.3f}, alpha_bar = {alpha.mean():.3f}")
