"""Footnote 11: numerical check that the social optimum is interior for intermediate theta.

Protocol: N_INSTANCES random connected networks with 4 to 6 agents; every agent with at least
two neighbors draws its rule at random among arithmetic mean, minimum and maximum; marginal
benefits and gamma are drawn at random and kept only if a > 0 and the planner's solution at
theta = 0 is interior, alpha_min > 2*gamma*n*alpha_bar/(1+2*gamma*n). For each instance and each
theta in THETAS, the planner's problem max_{q >= 0} W(q; theta) is solved from many starting
points (random starts, the consensus allocation, the theta = 0 solution), and the best
allocation found (the objective is non-smooth under min/max rules: numerical evidence, not a proof) is declared interior if its smallest coordinate exceeds INTERIOR_TOL.
N_INSTANCES * len(THETAS) = 285 tests with the default settings.
Reports the number of tests and the number of boundary optima found.
"""
import numpy as np
import networkx as nx
from scipy.optimize import minimize

SEED = 2026
N_INSTANCES = 95
THETAS = (0.5, 3.0, 30.0)
N_STARTS = 25
INTERIOR_TOL = 1e-6
rng = np.random.default_rng(SEED)


def random_instance():
    while True:
        n = int(rng.integers(4, 7))
        G = nx.gnp_random_graph(n, rng.uniform(0.4, 0.9), seed=int(rng.integers(1 << 30)))
        if not nx.is_connected(G):
            continue
        nbrs = [np.array(sorted(G[i])) for i in range(n)]
        rules = [rng.choice(["mean", "min", "max"]) if len(nbrs[i]) >= 2 else "mean" for i in range(n)]
        alpha = rng.uniform(0.5, 5.0, n)
        gamma = rng.uniform(0.0, 0.3)
        a = (1 + 2 * gamma) * alpha.min() - gamma * (n - 1) * alpha.max()
        interior0 = alpha.min() > 2 * gamma * n * alpha.mean() / (1 + 2 * gamma * n)
        if a > 0 and interior0:
            return n, nbrs, rules, alpha, gamma


def reference(q, nbrs, rules):
    ref = np.empty(len(q))
    for i, (nb, r) in enumerate(zip(nbrs, rules)):
        ref[i] = q[nb].mean() if r == "mean" else (q[nb].min() if r == "min" else q[nb].max())
    return ref


def welfare(q, theta, alpha, gamma, nbrs, rules):
    Q = q.sum()
    return (alpha * q - 0.5 * q ** 2 - gamma * q * Q
            - 0.5 * theta * (q - reference(q, nbrs, rules)) ** 2).sum()


def planner(theta, n, nbrs, rules, alpha, gamma):
    qmax = alpha.max() / (1 + 2 * gamma)
    vhat = alpha.mean() / (1 + 2 * gamma * n)
    q_zero = np.maximum(alpha - 2 * gamma * n * vhat, 0)            # theta = 0 planner solution
    starts = [np.full(n, vhat), q_zero] + [rng.uniform(0, qmax, n) for _ in range(N_STARTS)]
    best = None
    for x0 in starts:
        f = lambda q: -welfare(np.clip(q, 0, None), theta, alpha, gamma, nbrs, rules)
        r = minimize(f, x0, method="L-BFGS-B", bounds=[(0, 2 * qmax)] * n)
        r = minimize(f, r.x, method="Nelder-Mead", bounds=[(0, 2 * qmax)] * n,
                     options={"xatol": 1e-10, "fatol": 1e-13, "maxiter": 4000})
        x = np.clip(r.x, 0, None)
        val = welfare(x, theta, alpha, gamma, nbrs, rules)   # value at the feasible point
        if best is None or val > best[0]:
            best = (val, x)
    return best


tests = boundary = 0
for _ in range(N_INSTANCES):
    n, nbrs, rules, alpha, gamma = random_instance()
    for theta in THETAS:
        _, q = planner(theta, n, nbrs, rules, alpha, gamma)
        tests += 1
        if q.min() <= INTERIOR_TOL:
            boundary += 1
            print(f"boundary optimum: n={n}, gamma={gamma:.3f}, theta={theta}, "
                  f"rules={rules}, alpha={alpha.round(2)}, q={q.round(4)}")
print(f"{tests} tests, {boundary} with a boundary optimum")
