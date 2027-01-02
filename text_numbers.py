"""Every number quoted in the text of 'Who Sets the Norm in the Commons?'.
Run: python text_numbers.py (needs numpy, scipy). Stops with an error if a number differs."""
import numpy as np
from common import (CANAL, CANAL_A, V, V_A, eq, weights, program, references,
                    relative_values, arcs_of, values)

A = np.array(CANAL_A, float); G = 0.1; N = 6; K = 1 + G*(N+1); ONE = np.ones(N)
INF = 1e6  # stands for theta -> infinity

def solve(rules, th):
    """Equilibrium on the canal, by Newton's method.
    A rule is "mean" or "min"."""
    def refs(q):
        ref = np.zeros(N); J = np.zeros((N, N))
        for i, r in enumerate(rules):
            nb = CANAL[i]; x = q[nb]; k = int(np.argmin(x)); m = x[k]; n = len(x)
            low = np.eye(n)[k]; avg = np.ones(n)/n
            if r == "mean": ref[i], d = x.mean(), avg
            elif r == "min": ref[i], d = m, low
            J[i, nb] = d
        return ref, J
    def residual(q, t):
        ref, J = refs(q)
        return (1+G+t)*q - (A - G*q.sum() + t*ref), (1+G+t)*np.eye(N) + G - t*J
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
    print(f"{label:52s} {value:10.4f}   text: {quoted}")
    assert abs(value-quoted) <= 0.5*10**-digits + 1e-4, label

def rules(shown, special="min"):
    return [special if i in shown else "mean" for i in range(N)]

def c_of(D):
    return program(CANAL, A, ONE, set(D))[0]

print("--- canal ---")
links = arcs_of(CANAL); deg = np.array([len(x) for x in CANAL])
Q0 = solve(rules(()), 0).sum(); Qo = N*A.mean()/(1+2*G*N)
check("total use without comparisons", Q0, 30.59)
check("welfare without comparisons", welfare(rules(()), 0), 96.95)
check("efficient use Q^o", Qo, 23.64)
assert 28 < 100*(Q0/Qo-1) < 31                       # "about 30 percent"
check("c^o", A.mean()*K/(1+2*G*N), 6.70)
check("c_min", min((A[i]+A[j])/2 for i, j in links), 7.25)
check("c(empty set)", deg@A/deg.sum(), 8.45)
check("largest gamma allowed by Assumption 1", A.min()/(N*A.max()-(N+1)*A.min()), 7/11, 4)
for D, c, Q in (((), 8.45, 29.82), ((2,), 8.25, 29.12), ((2, 3), 7.25, 25.59), (range(N), 7.25, 25.59)):
    name = [i+1 for i in D]
    check(f"c, minimum shown to {name}", c_of(D), c); check(f"Q, minimum shown to {name}", N*c_of(D)/K, Q)
check("reduction, farmer 4 alone", N*(c_of(())-c_of((3,)))/K, 0.7, 1)
check("reduction, farmer 3 alone", N*(c_of(())-c_of((2,)))/K, 0.7, 1)
check("reduction, farmers 3 and 4", N*(c_of(())-c_of((2, 3)))/K, 4.2, 1)
check("c, farmer 4 half as sensitive", program(CANAL, A, [1,1,1,.5,1,1], {2,3})[0], 22/3, 4)

print("--- Table 1 ---")
table = {(): ([30.31, 30.18, 29.82], [96.46, 96.21, 95.41]),
         (2,): ([30.05, 29.78, 29.12], [97.35, 97.41, 96.92]),
         (2, 3): ([29.54, 28.85, 25.59], [98.70, 99.65, 101.73]),
         tuple(range(N)): ([28.72, 27.83, 25.59], [99.18, 100.06, 101.73])}
for shown, (Qs, Ws) in table.items():
    name = [i+1 for i in shown]
    for th, Q, W in zip((1, 2, INF), Qs, Ws):
        check(f"Q, minimum shown to {name}, theta={th:g}", solve(rules(shown), th).sum(), Q)
        check(f"W, minimum shown to {name}, theta={th:g}", welfare(rules(shown), th), W)
for th, pct in ((1, 56), (2, 63), (10, 84)):
    share = 100*(Q0-solve(rules((2, 3)), th).sum())/(Q0-solve(rules(range(N)), th).sum())
    check(f"share of reduction with two notes (%), theta={th}", share, pct, 0)
for th, w in ((1, 0.23), (10, 0.41)):
    check(f"weight of farmer 3, theta={th}", weights(CANAL, rules((2, 3)), CANAL_A, G, th)[1][2], w)

print("--- choosing one at a time (Section 5.2) ---")
def Qlim(shown): return N*c_of(shown)/K
assert min(range(N), key=lambda i: Qlim((i,))) == 1               # farmer 2 is the best single choice
assert min((i for i in range(N) if i != 1), key=lambda i: Qlim((1, i))) == 3   # then farmer 4
check("Q, minimum shown to farmers 2 and 4", Qlim((1, 3)), 26.91)

print("--- a removed link can raise use (Section 2.4) ---")
cut = [list(x) for x in CANAL]; cut[1].remove(2)                  # farmer 2 stops observing farmer 3
check("Q, farmer 2 no longer observes farmer 3", eq(cut, ["mean"]*N, CANAL_A, G, INF).sum(), 33.53)

print("--- milder pressure (Proposition 5) ---")
c, h = relative_values(A, ONE, lambda x: references(CANAL, x, {2, 3}))
assert np.allclose(h, [9, 6.25, 0, .25, 6, 8.25])
check("Q at theta=100", solve(rules((2, 3)), 100).sum(), 25.77)
check("guaranteed bound at theta=100", N*c/K + (1+G)*h.sum()/(K*100), 25.78)

print("--- two villages (Example 1) ---")
q = eq(V, ["mean"]*8, V_A, 0.05, INF); check("average: c", q.mean()*(1+0.05*9), 8.5)
q = eq(V, ["med"]*8, V_A, 0.05, INF); check("median: gap", q[:4].min()-q[4:].max(), 2.86)
# After Theorem 3: with median users elsewhere, a frugal decisive pair does not reach the bound
q = eq(V, ["med"]*6 + ["min"]*2, V_A, 0.05, INF)
check("median, farmers 7 and 8 frugal: total use", q.sum(), 45.52)
check("bound n c_min / K", 8*6.5/(1+0.05*9), 35.86)
assert 22 < 100*((sum(V_A)/1.45)/(sum(V_A)/(1+2*.05*8))-1) < 27     # "about a quarter"

print("--- lake fishery (Example 2) ---")
al = np.array([10, 9, 5, 4, 9, 10.]); g = 0.5; KL = 1 + 7*g
LAKE = [[(i-1) % 6, (i+1) % 6] for i in range(6)]
def lake(frugal, th):
    q = np.full(6, .5)
    for _ in range(400000):
        br = np.maximum(0, (al - g*(q.sum()-q) + th*references(LAKE, q, frugal))/(1+2*g+th))
        if np.abs(br-q).max() < 1e-11: return br
        q = (q+br)/2
    raise RuntimeError("no convergence")
q = lake(set(), 0)
check("total effort without comparisons", q.sum(), 10.9, 1); check("canoes ashore without comparisons", q[2]+q[3], 0)
joint = np.array([10, 9, 0, 0, 9, 10.]); Qj = 38/(1+4*2*g)
assert (al[2:4] - 2*g*Qj < 0).all()
check("joint-return optimum", Qj, 7.6, 1)
for th in (2, 10, 100):
    check(f"total effort, all average, theta={th}", lake(set(), th).sum(), 10.44)
check("norm in days, all average", program(LAKE, al, ONE, set())[0]/KL, 1.74)
c, pi = program(LAKE, al, ONE, {2, 3}); assert np.allclose(pi, [0, 0, .5, .5, 0, 0])
check("c, canoes frugal", c, 4.5)
# the cooperative stops telling canoe 3 about site 2, and canoe 4 about site 5: same effort at every theta
PRUNED = [list(x) for x in LAKE]; PRUNED[2].remove(1); PRUNED[3].remove(4)
for th in (0, .5, 1.5, 3, 10, 100):
    q = np.full(6, .5)
    for _ in range(400000):
        br = np.maximum(0, (al - g*(q.sum()-q) + th*references(PRUNED, q, set()))/(1+2*g+th))
        if np.abs(br-q).max() < 1e-11: break
        q = (q+br)/2
    assert np.abs(br - lake({2, 3}, th)).max() < 1e-8, th
print("lake: cutting two links is the same as two frugal canoes, at every theta checked"); check("total effort, canoes frugal", 6*c/KL, 6)
assert (10.44-6)/10.44 > .40
for frugal, boat, th in ((set(), 2, .29), (set(), 3, 1.0), ({2, 3}, 2, 1.4), ({2, 3}, 3, 4.2)):
    d = .05*th                                          # the text quotes these rounded
    assert lake(frugal, th-d)[boat] == 0 and lake(frugal, th+d)[boat] > 0
    print(f"canoe {boat+1} puts to sea near theta={th}, frugal {sorted(i+1 for i in frugal)}: confirmed")
c, pi = program(LAKE, [10, 9, 5, 10, 9, 4], ONE, {2, 5}); assert pi.min() > 0
check("canoes on opposite shores", c, 7.72)
print("--- cutting links instead (Theorem 3(iii), Figure 1, Table 1) ---")
def cut(links):
    N2 = [list(x) for x in CANAL]
    for i, j in links:                                   # farmer i stops observing farmer j
        N2[i-1].remove(j-1)
    return N2
def total(N2, frugal, th):
    W = values(N2, A, ONE, frugal, th/(1+G))[0]; return W.sum()/K
for frugal, links in (({2}, [(3, 2)]), ({2, 3}, [(3, 2), (4, 5)])):
    for th in (0.01, 0.1, 1, 2, 10, 100, INF):
        a = values(CANAL, A, ONE, frugal, th/(1+G))[0]; b = values(cut(links), A, ONE, set(), th/(1+G))[0]
        assert np.abs(a-b).max() < 1e-8, (frugal, th)
    print(f"cutting {links} is the same as frugal {sorted(i+1 for i in frugal)} at every theta checked")
arcs_c = [(i+1, j+1) for i, j in arcs_of(CANAL) if len(CANAL[i]) > 1]
assert min(total(cut([l]), set(), INF) for l in arcs_c) > total(cut([(3, 2), (4, 5)]), set(), INF) + 1
print("no single cut does as well as the two")
print("--- norms of restraint (Section 6.3) ---")
def restraint(net, a, g, th):
    a = np.asarray(a, float); q = a/(1+g*(len(a)+1))
    for _ in range(400000):
        R = np.array([q[net[i]].mean() for i in range(len(a))])
        free = (a-g*(q.sum()-q))/(1+2*g)
        new = np.maximum(0, np.where(free <= R, free, (a-g*(q.sum()-q)+th*R)/(1+2*g+th)))
        if np.abs(new-q).max() < 1e-11: return new
        q = (q+new)/2
    raise RuntimeError("no convergence")
check("canal under restraint, total use (theta=1e4)", restraint(CANAL, A, G, 1e4).sum(), 24.71, 1)
check("canal under restraint, limit total use", N*A.min()/K, 24.71)
check("lake under restraint, days per skipper (theta=1e4)", restraint([[(i-1)%6,(i+1)%6] for i in range(6)], [10,9,5,4,9,10], .5, 1e4).mean(), 4/4.5, 2)
check("lake: c^o", np.mean([10,9,5,4,9,10])*4.5/7, 5.0, 1)

print("All numbers match.")
