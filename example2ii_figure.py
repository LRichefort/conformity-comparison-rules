"""Figure 1 (Example 2(ii)): six-agent star with a finite non-arithmetic center.

Agent 0 is the center (agent 2 in the paper); agents 1-5 are the peripheral agents.
Interior equilibrium conditions (a > 0):
    (1 + 2*gamma + theta) q_i = alpha_i - gamma * Q_{-i} + theta * qref_i,
where the center's reference is the power mean of order beta of the peripheral
agents' consumption, and each peripheral agent takes the center as reference.

Output (PNG, PDF and EPS versions): example2ii_plot.png (Figure 1) and the numbers quoted in Example 2(ii).
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.labelsize': 13, 'xtick.labelsize': 11, 'ytick.labelsize': 11, 'axes.labelpad': 8})
from scipy.optimize import root

# Parameters
alpha = np.array([1.0, 1.0, 12.0, 12.0, 1.0, 3.0])
beta, gamma = 20.0, 0.0125
n = len(alpha)
K = 1 + gamma * (n + 1)


def power_mean(x, b):
    """Power mean of order b, rescaled by max(x) to avoid overflow for large b."""
    m = x.max()
    return m * np.mean((x / m) ** b) ** (1.0 / b)


def residual(q, theta):
    Q = q.sum()
    ref = np.concatenate([[power_mean(q[1:], beta)], np.full(n - 1, q[0])])
    return alpha - (1 + 2 * gamma + theta) * q - gamma * (Q - q) + theta * ref


def equilibrium_at_zero():
    """Exact equilibrium at theta = 0: q_i = (alpha_i - d0)/(1 + gamma), d0 = gamma * Q*(0)."""
    d0 = gamma * n * alpha.mean() / K
    return (alpha - d0) / (1 + gamma)


def aggregate_path(thetas):
    """Aggregate consumption Q*(theta); each solve is warm-started from the previous one
    (the equilibrium is unique here, Proposition 2(i))."""
    q = equilibrium_at_zero()
    out = []
    for th in thetas:
        sol = root(residual, q, args=(th,), method="hybr", tol=1e-12)
        q = sol.x
        err = np.abs(residual(q, th)).max()
        assert err < 1e-9, f"solver did not converge at theta={th}: residual {err:.2e}"
        out.append(q.sum())
    return np.array(out)


thetas = np.concatenate([[0.0], np.geomspace(0.005, 2000, 500)])
Q = aggregate_path(thetas)
d = Q - Q[0]

# Strong-conformity limit: Q*(inf) - Q*(0) = n (c - abar) / K, c = degree-weighted average
c = (5 * alpha[0] + alpha[1:].sum()) / 10
limit = n * (c - alpha.mean()) / K

# Turning points: first local minimum (theta <= 1), then the maximum that follows it
i_min = np.argmin(np.where(thetas <= 1, d, np.inf))
i_max = i_min + np.argmax(d[i_min:])
print(f"Q*(0) = {Q[0]:.3f}, c = {c:.3f}, limit = {limit:.3f}")
print(f"local min {d[i_min]:.3f} at theta = {thetas[i_min]:.3f}; "
      f"local max {d[i_max]:.3f} at theta = {thetas[i_max]:.3f}")

# Marginal effect at 0 (finite difference); the paper reports approx. -12.3
h = 1e-6
dQ0 = (aggregate_path([h])[0] - Q[0]) / h
print(f"(Q*)'(0) ~ {dQ0:.2f}")

# Figure
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
m = thetas <= 8
ax[0].plot(thetas[m], d[m], color="#1f77b4")
ax[0].axhline(0, color="gray", lw=0.8)
ax[0].plot([thetas[i_min], thetas[i_max]], [d[i_min], d[i_max]], "ro")
ax[0].set_xlim(0, 8)
ax[0].set_xlabel(r"$\theta$")
ax[0].set_ylabel(r"$Q^*(\theta)-Q^*(0)$")
ax[0].grid(alpha=0.3)

ax[1].plot(thetas[1:], d[1:], color="#1f77b4")
ax[1].set_xscale("log")
ax[1].axhline(0, color="gray", lw=0.8)
ax[1].axhline(limit, color="k", ls="--", lw=0.9)
ax[1].set_xlabel(r"$\theta$ (log scale)")
ax[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("example2ii_plot.png", dpi=200)
plt.savefig("example2ii_plot.pdf")   # vector version for the journal
plt.savefig("example2ii_plot.eps")
