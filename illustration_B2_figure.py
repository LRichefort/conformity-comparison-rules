"""Illustration B2: five-agent network with min- and max-oriented agents.

Code index i corresponds to agent i+1 in the paper; EDGES are in code indices.
Rules: agents 1 and 3 max-oriented, agents 2 and 4 min-oriented (agent 5 has one neighbor).
Output (PNG, PDF and EPS versions): strong_nonmono_plot_v2.png (Figure B1) and the numbers quoted in Illustration B2.
Equilibrium: (1+gamma+theta) q_i + gamma Q - theta * ref_i = alpha_i, solved by iterating
on the argmax/argmin neighbors (policy iteration), warm-started along theta.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.labelsize': 13, 'xtick.labelsize': 11, 'ytick.labelsize': 11, 'axes.labelpad': 8})

EDGES = [(0, 2), (0, 3), (0, 1), (1, 3), (1, 2), (3, 4)]
RULES = ['max', 'min', 'max', 'min', 'mean']
ALPHA = np.array([1.0, 13.0, 2.0, 6.0, 2.0])
GAMMA = 0.0101
n = len(ALPHA)
ADJ = {i: np.array(sorted([b for a, b in EDGES if a == i] + [a for a, b in EDGES if b == i])) for i in range(n)}

def solve(theta, q):
    """Policy iteration on the argmax/argmin neighbors; raises if it does not converge."""
    for _ in range(100):
        R = np.zeros((n, n))
        for i in range(n):
            nb = ADJ[i]
            if RULES[i] == 'mean' or len(nb) == 1:
                R[i, nb] = 1 / len(nb)
            elif RULES[i] == 'max':
                R[i, nb[np.argmax(q[nb])]] = 1
            else:
                R[i, nb[np.argmin(q[nb])]] = 1
        A = (1 + GAMMA + theta) * np.eye(n) + GAMMA * np.ones((n, n)) - theta * R
        q_new = np.linalg.solve(A, ALPHA)
        if np.max(np.abs(q_new - q)) < 1e-12:
            return q_new
        q = q_new
    raise RuntimeError(f"policy iteration did not converge at theta={theta}")

thetas = np.concatenate([[0.0], np.geomspace(0.005, 1e4, 600)])
q = ALPHA / (1 + GAMMA * (n + 1))
Q, spread = [], []
for th in thetas:
    q = solve(th, q)
    Q.append(q.sum()); spread.append(q.max() - q.min())
Q = np.array(Q); d = Q - Q[0]

k = [i for i in range(1, len(d) - 1) if (d[i] - d[i - 1]) * (d[i + 1] - d[i]) < 0 and abs(d[i]) > 1e-6]
print(f"Q*(0) = {Q[0]:.3f}; Q*(1e4) - Q*(0) = {d[-1]:.3f}; spread at 1e4 = {spread[-1]:.4f}; consensus ~ {Q[-1]/n:.4f}")
print("interior extrema (theta, Q-Q0):", [(round(thetas[i], 3), round(d[i], 3)) for i in k])

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
m = thetas <= 6
ax[0].plot(thetas[m], d[m], color="#1f77b4")
ax[0].axhline(0, color="gray", lw=0.8)
ax[0].plot([thetas[i] for i in k if thetas[i] <= 6], [d[i] for i in k if thetas[i] <= 6], "ro")
ax[0].set_xlim(0, 6); ax[0].set_xlabel(r"$\theta$"); ax[0].set_ylabel(r"$Q^*(\theta)-Q^*(0)$"); ax[0].grid(alpha=0.3)
ax[1].plot(thetas[1:], d[1:], color="#1f77b4"); ax[1].set_xscale("log")
ax[1].axhline(0, color="gray", lw=0.8); ax[1].axhline(d[-1], color="k", ls="--", lw=0.9)
ax[1].set_xlabel(r"$\theta$ (log scale)"); ax[1].grid(alpha=0.3)
plt.tight_layout(); plt.savefig("strong_nonmono_plot_v2.png", dpi=200)
plt.savefig("strong_nonmono_plot_v2.pdf")   # vector version for the journal
plt.savefig("strong_nonmono_plot_v2.eps")
