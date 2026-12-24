"""Numbers quoted in the text: canal, Table 1, Proposition 4, two villages.
Run: python text_numbers.py (needs numpy). Stops with an error if a number differs."""
import numpy as np
from common import CANAL, CANAL_A, V, V_A, eq, weights

A = np.array(CANAL_A, float); G = 0.1; N = 6; K = 1 + G*(N+1)
INF = 1e6  # stands for theta -> infinity

def solve(rules, th):
    """Equilibrium on the canal, by Newton's method.
    A rule is "mean", "min", ("beta", b) or ("blend", e)."""
    def refs(q):
        """References and their derivatives with respect to the uses."""
        ref = np.zeros(N); J = np.zeros((N, N))
        for i, r in enumerate(rules):
            nb = CANAL[i]; x = q[nb]; k = int(np.argmin(x)); m = x[k]; n = len(x)
            low = np.eye(n)[k]; avg = np.ones(n)/n
            if r == "mean": ref[i], d = x.mean(), avg
            elif r == "min": ref[i], d = m, low
            elif r[0] == "blend": e = r[1]; ref[i], d = (1-e)*m + e*x.mean(), (1-e)*low + e*avg
            else:
                b = r[1]; M = m*np.mean((x/m)**b)**(1/b); ref[i], d = M, (M/x)**(1-b)/n
            J[i, nb] = d
        return ref, J
    def residual(q, t):
        ref, J = refs(q)
        F = (1+G+t)*q - (A - G*q.sum() + t*ref)
        return F, (1+G+t)*np.eye(N) + G - t*J
    q = A/K
    for t in [s for s in (0.1, 1, 10, 100, 1e3, 1e4, 1e5) if s < th] + [th]:
        for _ in range(200):
            F, DF = residual(q, t)
            if np.abs(F).max() < 1e-10*(1+t): break
            step = np.linalg.solve(DF, F); h = 1.0
            while h > 1e-8 and np.linalg.norm(residual(q-h*step, t)[0]) > (1-h/2)*np.linalg.norm(F):
                h /= 2
            q = q - h*step
        else:
            raise RuntimeError(f"no convergence at theta={t}")
    return q

def welfare(rules, th):
    q = solve(rules, th)
    r = np.array([q[CANAL[i]].min() if rules[i] == "min" else q[CANAL[i]].mean() for i in range(N)])
    return A@q - 0.5*q@q - G*q.sum()**2 - th/2*((q-r)**2).sum()

def check(label, value, quoted, digits=2):
    print(f"{label:45s} {value:10.4f}   text: {quoted}")
    assert abs(value-quoted) <= 0.5*10**-digits + 1e-4, label

def rules(shown, special="min"):
    return [special if i in shown else "mean" for i in range(N)]

# benchmarks
links = [(i, j) for i in range(N) for j in CANAL[i]]
deg = np.array([len(x) for x in CANAL])
check("total use without conformity", solve(rules(()), 0).sum(), 30.59)
check("welfare without conformity", welfare(rules(()), 0), 96.95)
check("efficient use Q^o", N*A.mean()/(1+2*G*N), 23.64)
check("c^o", A.mean()*K/(1+2*G*N), 6.70)
check("c_min", min((A[i]+A[j])/2 for i, j in links), 7.25)
check("c_AM", deg@A/deg.sum(), 8.45)

# Table 1 (displays: no one, farmer 3, farmers 3 and 4, everyone)
table = {(): ([30.31, 30.18, 29.82], [96.46, 96.21, 95.41]),
         (2,): ([30.05, 29.78, 29.12], [97.35, 97.41, 96.92]),
         (2, 3): ([29.54, 28.85, 25.59], [98.70, 99.65, 101.73]),
         tuple(range(N)): ([28.72, 27.83, 25.59], [99.18, 100.06, 101.73])}
for shown, (Qs, Ws) in table.items():
    name = [i+1 for i in shown]
    for th, Q, W in zip((1, 2, INF), Qs, Ws):
        check(f"Q, minimum shown to {name}, theta={th:g}", solve(rules(shown), th).sum(), Q)
        check(f"W, minimum shown to {name}, theta={th:g}", welfare(rules(shown), th), W)

# share of the reduction obtained with two notes instead of six
Q0 = solve(rules(()), 0).sum()
for th, pct in ((1, 56), (2, 63), (10, 84)):
    share = 100*(Q0-solve(rules((2, 3)), th).sum())/(Q0-solve(rules(range(N)), th).sum())
    check(f"share of reduction (%), theta={th}", share, pct, 0)

# weights of farmers 3 and 4
for th, w in ((1, 0.23), (10, 0.41)):
    check(f"weight of farmer 3, theta={th}", weights(CANAL, rules((2, 3)), CANAL_A, G, th)[1][2], w)

# Proposition 4: how robust is the minimum?
power = rules((2, 3), ("beta", -100))
for th, qb, qm in ((10, 27.82, 26.95), (100, 29.60, 25.77)):
    check(f"exponent -100, theta={th}", solve(power, th).sum(), qb)
    check(f"exact minimum, theta={th}", solve(rules((2, 3)), th).sum(), qm)
check("exponent -100, strong pressure", solve(power, INF).sum(), 29.82)
check("blend eps=0.1, strong pressure", solve(rules((2, 3), ("blend", 0.1)), INF).sum(), 26.51)

# two villages (Example 1)
for kind, gap in (("med", 3/1.05),):
    q = eq(V, [kind]*8, V_A, 0.05, INF)
    check("villages, median: gap under strong pressure", q[:4].min()-q[4:].max(), round(gap, 2))
q = eq(V, ["mean"]*8, V_A, 0.05, INF)
check("villages, average: c", q.mean()*(1+0.05*9), 8.5)
print("All numbers match.")
