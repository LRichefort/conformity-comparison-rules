"""Checks the closed forms and the numbers quoted in the text that are not covered by the
figure scripts: five-agent path (Section 5.2), Example 1, Example 2(i), the examples of
Section 5.3, Illustration B1, the value of Lambda and the exact limit -4/K in Illustration B2,
and the monotone decrease of Q* with an arithmetic center in Example 2(ii).
Every check is an assertion; the script prints "all checks passed" at the end.
"""
import numpy as np
from scipy.optimize import minimize

HUGE = 1e8   # stands for theta -> infinity


def equilibrium(theta, nbrs, rules, alpha, gamma, q=None):
    """Interior equilibrium: (1+gamma+theta) q_i + gamma Q - theta ref_i = alpha_i,
    solved by policy iteration on the argmin/argmax neighbors."""
    n = len(alpha)
    q = alpha / (1 + gamma * (n + 1)) if q is None else q
    for _ in range(500):
        R = np.zeros((n, n))
        for i, nb in enumerate(nbrs):
            if rules[i] == "mean" or len(nb) == 1:
                R[i, nb] = 1 / len(nb)
            elif rules[i] == "max":
                R[i, nb[np.argmax(q[nb])]] = 1
            else:
                R[i, nb[np.argmin(q[nb])]] = 1
        A = (1 + gamma + theta) * np.eye(n) + gamma * np.ones((n, n)) - theta * R
        qn = np.linalg.solve(A, alpha)
        if np.abs(qn - q).max() < 1e-13:
            return qn
        q = qn
    raise RuntimeError("no convergence")


def Qpath(nbrs, rules, alpha, gamma):
    """Q*(0), (Q*)'(0) by finite difference, Q*(inf) - Q*(0)."""
    Q0 = equilibrium(0.0, nbrs, rules, alpha, gamma).sum()
    h = 1e-7
    dQ = (equilibrium(h, nbrs, rules, alpha, gamma).sum() - Q0) / h
    return Q0, dQ, equilibrium(HUGE, nbrs, rules, alpha, gamma).sum() - Q0


def close(x, y, tol=1e-4):
    assert abs(x - y) < tol, f"{x} != {y}"


# ---- five-agent path, arithmetic rules (Section 5.2): gamma = 0.1
path = [np.array([1]), np.array([0, 2]), np.array([1, 3]), np.array([2, 4]), np.array([3])]
alpha = np.array([10, 11, 5.5, 11, 10.0]); g = 0.1
Q0, dQ, dinf = Qpath(path, ["mean"] * 5, alpha, g)
close(dQ, 1 / ((1 + g) * (1 + 6 * g)), 1e-5)
close(dinf, -5 / (8 * (1 + 6 * g)), 1e-4)

# ---- Example 1: path 1-2-3-4, beta_2 = +inf, beta_3 = -inf, alpha = (62,58,52,48), gamma = 0.1
nb = [np.array([1]), np.array([0, 2]), np.array([1, 3]), np.array([2])]
rules = ["mean", "max", "min", "mean"]
alpha = np.array([62, 58, 52, 48.0]); g = 0.1
close((1 + 2 * g) * alpha.min() - g * 3 * alpha.max(), 39, 1e-9)          # a = 39
for th in (0.0, 1.0, 10.0, HUGE):
    q = equilibrium(th, nb, rules, alpha, g)
    close(q[0] + q[1], ((1 + 3 * g) * 120 - 2 * g * 100) / ((1 + g) * (1 + 5 * g)), 1e-6)   # Sigma+
    assert min(q[:2]) - max(q[2:]) >= 6 / 1.1 - 1e-9                      # Proposition 4 bound
q = equilibrium(HUGE, nb, rules, alpha, g)
close(q[0] - q[2], 100 / 11, 1e-5)                                         # limiting gap

# ---- Example 2(i): three-agent star, center 2 min-oriented
a1, dl, et, g = 3.0, 0.5, 1.0, 0.2                                         # a1 > eta > delta > 0
assert g < (a1 - et) / (2 * (dl + et))
star = [np.array([1]), np.array([0, 2]), np.array([1])]
alpha = np.array([a1, a1 + dl, a1 - et])
Q0, dQ, dinf = Qpath(star, ["mean", "min", "mean"], alpha, g)
close((1 + 4 * g) * dQ, dl / (1 + g), 1e-5)
close(dinf, (dl - et) / (2 * (1 + 4 * g)), 1e-4)

# ---- Section 5.3: star with n = 5, gamma = 0.1, alpha = (1,1,2,2,2) (center first)
star5 = [np.array([1, 2, 3, 4])] + [np.array([0])] * 4
alpha = np.array([1, 1, 2, 2, 2.0]); g = 0.1; n = 5
Qo = n * alpha.mean() / (1 + 2 * g * n)
Q0, _, dmin = Qpath(star5, ["min"] + ["mean"] * 4, alpha, g)
_, _, dari = Qpath(star5, ["mean"] * 5, alpha, g)
close(Q0, 5, 1e-9); close(Qo, 4, 1e-9)
close(Q0 + dmin, 3.125, 1e-4); close(Q0 + dari, 4.2969, 1e-3)

# ---- interior-optimum counterexample: n = 5, gamma = 0.2, alpha = (0.6,1,1,1,1) at theta = 0
alpha = np.array([0.6, 1, 1, 1, 1.0]); g = 0.2; n = 5
assert (1 + 2 * g) * alpha.min() - g * (n - 1) * alpha.max() > 0           # a > 0
assert alpha.min() < 2 * g * n * alpha.mean() / (1 + 2 * g * n)            # planner not interior

# ---- Illustration B1: path 1-2-3, alpha = (11,1,11), gamma = .01, theta = .5, center min
a = np.array([11, 1, 11.0]); g, th = 0.01, 0.5
def W(q):
    ref = np.array([q[1], min(q[0], q[2]), q[1]])
    return (a * q - .5 * q ** 2 - g * q * q.sum() - th / 2 * (q - ref) ** 2).sum()
rng = np.random.default_rng(0)
best = max(-minimize(lambda q: -W(q), x0, bounds=[(0, 30)] * 3, method="L-BFGS-B").fun
           for x0 in rng.random((200, 3)) * 20)
close(best, 54675 / 583, 1e-6)
qA = np.array([4570, 2980, 5100]) / 583
close(W(qA), 54675 / 583, 1e-9); close(W(qA[::-1]), 54675 / 583, 1e-9)

# ---- Illustration B2: Lambda = 10 (Proposition 5, all rules commute with translations)
alpha = np.array([1, 13, 2, 6, 2.0]); g = 0.0101
nb2 = [[1, 2, 3], [0, 2, 3], [0, 1], [0, 1, 4], [3]]
rl = ["max", "min", "max", "min", "mean"]
L = sum((max(alpha[j] for j in nb2[i]) if rl[i] == "max" else min(alpha[j] for j in nb2[i])
         if rl[i] == "min" else np.mean([alpha[j] for j in nb2[i]])) - alpha[i] for i in range(5))
close(L, 10, 1e-9)
K = 1 + g * 6
close(L / ((1 + g) * K), 9.33, 5e-3)
# exact strong-conformity limit: phi solves T(phi) - phi = 4 (Theorem 1 argument, assuming consensus)
phi = np.array([6, 9, 7, 0, -2.0])
for i in range(5):
    dd = phi[nb2[i]] - phi[i]
    rho = dd.max() if rl[i] == "max" else dd.min() if rl[i] == "min" else dd.mean()
    close(alpha[i] + rho, 4, 1e-12)
close(-4 / K, -3.77145, 1e-5)

# ---- Proposition 5 without any uniqueness assumption
# (a) exact identity K (Q*(theta) - Q*(0)) = theta (sum_i qtilde_i(q*) - Q*(theta)), mixed rules, several theta
rng2 = np.random.default_rng(5)
for _ in range(20):
    n = int(rng2.integers(4, 7))
    nbrs, rules = [], []
    A = np.triu((rng2.random((n, n)) < 0.7).astype(int), 1)
    A = A + A.T
    for i in range(n - 1):                      # ensure connectivity with a path
        A[i, i + 1] = A[i + 1, i] = 1
    nbrs = [np.flatnonzero(A[i]) for i in range(n)]
    rules = [str(rng2.choice(["mean", "min", "max"])) if len(nbrs[i]) >= 2 else "mean" for i in range(n)]
    alpha = rng2.uniform(2, 6, n); g = 0.02
    K = 1 + g * (n + 1)
    for th in (0.3, 3.0, 30.0):
        q = equilibrium(th, nbrs, rules, alpha, g)
        ref = np.array([q[nb].mean() if r == "mean" else (q[nb].min() if r == "min" else q[nb].max())
                        for nb, r in zip(nbrs, rules)])
        Q0 = n * alpha.mean() / K
        close(K * (q.sum() - Q0), th * (ref.sum() - q.sum()), 1e-9)

# (b) tie case: center min-oriented, the two peripheral agents have the same alpha
alpha = np.array([3.0, 3.5, 3.0]); g = 0.1; n = 3; K = 1 + g * 4
star3 = [np.array([1]), np.array([0, 2]), np.array([1])]
d0 = g * n * alpha.mean() / K
Lam = (alpha[1] - alpha[0]) + (min(alpha[0], alpha[2]) - alpha[1]) + (alpha[1] - alpha[2])
Q0, dQ, _ = Qpath(star3, ["mean", "min", "mean"], alpha, g)
close(dQ, Lam / ((1 + g) * K), 1e-5)

# ---- Example 2(ii) with an ARITHMETIC center: Q* only falls
alpha = np.array([1, 1, 12, 12, 1, 3.0]); g = 0.0125
star6 = [np.arange(1, 6)] + [np.array([0])] * 5
Qs = np.array([equilibrium(t, star6, ["mean"] * 6, alpha, g).sum()
               for t in np.concatenate([[0.0], np.geomspace(1e-4, 1e5, 1500)])])
assert np.all(np.diff(Qs) <= 1e-9) and Qs[-1] < Qs[0]

print("all checks passed")
