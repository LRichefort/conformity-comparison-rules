"""Figure of total use and welfare on the canal (design_plot.pdf)."""

import numpy as np, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = sys.argv[1] if len(sys.argv) > 1 else "./"
plt.rcParams.update({"font.family":"serif","mathtext.fontset":"cm","font.size":8,"axes.grid":True,
    "grid.alpha":0.25,"axes.linewidth":0.6,"pdf.fonttype":42,"legend.fontsize":7,"legend.frameon":False})
LOG = np.logspace(-2, 3, 200)
# ---------- translation-invariant networks (mean / min / max) via policy iteration ----------
def eq_TI(alpha, nb, kind, gam, th):
    alpha = np.asarray(alpha, float); n = len(alpha); K = 1+gam*(n+1); lam = th/(1+gam+th)
    ch = {i: nb[i][0] for i in range(n)}
    for _ in range(300):
        P = np.zeros((n, n))
        for i in range(n):
            if kind[i] == "mean": P[i, nb[i]] = 1/len(nb[i])
            else: P[i, ch[i]] = 1
        V = (1-lam)*np.linalg.solve(np.eye(n)-lam*P, alpha); new = dict(ch)
        for i in range(n):
            if kind[i] == "max":
                j = max(nb[i], key=lambda k: V[k]);  new[i] = j if V[j] > V[ch[i]]+1e-13 else ch[i]
            elif kind[i] == "min":
                j = min(nb[i], key=lambda k: V[k]);  new[i] = j if V[j] < V[ch[i]]-1e-13 else ch[i]
        if new == ch: break
        ch = new
    Q = V.sum()/K
    return (V-gam*Q)/(1+gam), Q

out = {}
# ---------- the canal: six users on a line ----------
a7 = np.array([10, 9, 7, 7.5, 9, 9.5]); g7 = 0.1
nb7 = {0:[1], 1:[0,2], 2:[1,3], 3:[2,4], 4:[3,5], 5:[4]}
def welfare(q, kind, th):
    r = np.array([q[nb7[i]].min() if kind[i] == "min" else q[nb7[i]].mean() for i in range(6)])
    return a7@q-0.5*q@q-g7*q.sum()**2-th/2*((q-r)**2).sum()
Qo7 = 6*a7.mean()/(1+2*g7*6); W07 = welfare(eq_TI(a7, nb7, ["mean"]*6, g7, 0)[0], ["mean"]*6, 0)
displays = [("no one (average)", (), "k", ":"), ("user 3", (2,), "#E69F00", "--"),
            ("users 3 and 4", (2, 3), "#0072B2", "-"), ("everyone", range(6), "#D55E00", "-.")]
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.9)); out["design"] = {}
for name, S, col, ls in displays:
    kind = ["min" if i in S else "mean" for i in range(6)]
    res = [eq_TI(a7, nb7, kind, g7, t) for t in LOG]
    mk = dict(zip([d[0] for d in displays], "osD^"))[name]; k = [d[0] for d in displays].index(name)
    style = dict(marker=mk, ms=4, markevery=(5*k, 24), mfc="white" if name in ("user 3", "everyone") else col)
    axs[0].plot(LOG, [Q for q, Q in res], color=col, ls=ls, lw=1.4, label=name, **style)
    axs[1].plot(LOG, [welfare(q, kind, t) for (q, Q), t in zip(res, LOG)], color=col, ls=ls, lw=1.4, **style)
    out["design"][name] = [(t, eq_TI(a7, nb7, kind, g7, t)[1], welfare(eq_TI(a7, nb7, kind, g7, t)[0], kind, t))
                           for t in (1, 2, 10, 1e6)]
axs[0].axhline(Qo7, color="gray", lw=0.9); axs[0].text(1.2e-2, Qo7+0.2, r"target $Q^o$", fontsize=7)
axs[1].axhline(W07, color="gray", lw=0.9); axs[1].text(1.2e-2, W07-1.3, "gray line: no conformity", fontsize=7)
for a_ in axs: a_.set_xscale("log"); a_.set_xlabel(r"$\theta$ (log scale)")
axs[0].set_ylim(23, 31.5); axs[0].set_ylabel(r"$Q^*(\theta)$"); axs[1].set_ylabel(r"$W$")
fig.legend(*axs[0].get_legend_handles_labels(), ncol=4, loc="lower center", title="shown the minimum", title_fontsize=7)
fig.tight_layout(rect=(0, 0.13, 1, 1)); fig.savefig(OUT+"design_plot.pdf"); plt.close(fig)
