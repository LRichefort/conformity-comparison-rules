"""Numerical checks of the results of 'Who Sets the Norm in the Commons?' on random networks.
Run: python verify_norm.py (needs numpy, scipy). Stops with an error if a check fails; takes a few minutes."""
import itertools
import numpy as np
from common import program, references, relative_values, values, arcs_of

rng = np.random.default_rng(7)

def digraph(n):
    """Strongly connected: a ring plus random arcs."""
    N = [{(i + 1) % n} for i in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j and rng.random() < 0.3:
                N[i].add(j)
    return [sorted(s) for s in N]

def graph(n):
    """Connected reciprocal network: a random tree plus random links."""
    N = [set() for _ in range(n)]
    for i in range(1, n):
        j = int(rng.integers(i)); N[i].add(j); N[j].add(i)
    for i, j in itertools.combinations(range(n), 2):
        if rng.random() < 0.3:
            N[i].add(j); N[j].add(i)
    return [sorted(s) for s in N]

def cycles(N):
    n = len(N)
    for r in range(2, n + 1):
        for c in itertools.permutations(range(n), r):
            if c[0] == min(c) and all(c[(t + 1) % r] in N[c[t]] for t in range(r)):
                yield c

def decisive(N, al, k):
    w = 1/np.asarray(k)
    return min((sum(w[i]*al[i] for i in c)/sum(w[i] for i in c), c) for c in cycles(N))

def draw(net=digraph, low=1, high=10):
    n = int(rng.integers(3, 7))
    D = {i for i in range(n) if rng.random() < .5}
    return n, net(n), rng.uniform(low, high, n), rng.uniform(.3, 3, n), D

def passed(name):
    print("PASS ", name, flush=True)

# Proposition 2: frugal comparisons lower total use
for _ in range(200):
    n, N, al, k, D = draw()
    D2 = D | {i for i in range(n) if rng.random() < .5}
    for t in (.5, 5, 50):
        assert values(N, al, k, D2, t)[0].sum() <= values(N, al, k, D, t)[0].sum() + 1e-9
passed("Proposition 2 (frugal comparisons lower use)")

# Theorems 1 and 2, Proposition 5
for _ in range(250):
    n, N, al, k, D = draw()
    c, pi = program(N, al, k, D)
    cv, h = relative_values(al, k, lambda x: references(N, x, D))
    assert abs(c - cv) < 1e-7 and al.min() - 1e-9 <= c <= al.max() + 1e-9
    H = h.max()
    for t in (.5, 5, 500):                       # t = theta/(1+gamma)
        V, P = values(N, al, k, D, t)
        lam = t*k/(1 + t*k)
        z = np.linalg.solve((np.eye(n) - np.diag(lam) @ P).T, np.ones(n)/n)
        mu = (1 - lam)*z
        assert abs(mu.sum() - 1) < 1e-9 and mu.min() > 0 and abs(V.sum() - n*mu @ al) < 1e-7
        assert (V - c >= (h - H)/t - 1e-8).all() and (V - c <= h/t + 1e-8).all()
passed("Theorem 1(i), Theorem 2(i)-(ii) and Proposition 5 (two-sided bounds)")

# Theorem 3 (i) and (iii)
for net in (digraph, graph):
    for _ in range(150):
        n, N, al, k, D = draw(net)
        best, cyc = decisive(N, al, k)
        assert program(N, al, k, D)[0] >= best - 1e-9
        assert abs(program(N, al, k, {i for i in cyc if len(N[i]) > 1})[0] - best) < 1e-8
        if net is graph:
            w = 1/k
            link = min(((w[i]*al[i] + w[j]*al[j])/(w[i] + w[j]), (i, j)) for i, j in arcs_of(N))
            assert abs(link[0] - best) < 1e-9 and abs(program(N, al, k, set(link[1]))[0] - best) < 1e-8
passed("Theorem 3(ii) and (iv) (decisive cycles; two users in reciprocal networks)")

# Theorem 3(ii): no profile of order statistics goes below c_min
for _ in range(60):
    n, N, al, k, D = draw()
    best = decisive(N, al, k)[0]
    weights = [rng.dirichlet(np.ones(len(N[i]))*.3) for i in range(n)]
    t = 500.0; V = al.copy()
    for _ in range(200000):
        new = (al + t*k*np.array([weights[i] @ np.sort(V[N[i]]) for i in range(n)]))/(1 + t*k)
        if np.abs(new - V).max() < 1e-12:
            break
        V = new
    lowest = values(N, al, k, set(range(n)), t)[0]
    c_all, h = relative_values(al, k, lambda x: references(N, x, set(range(n))))
    assert abs(c_all - best) < 1e-7                      # all frugal users reach c_min
    assert V.sum() >= lowest.sum() - 1e-7                # any order statistic extracts at least as much
    assert lowest.sum() >= n*best - n*h.max()/t - 1e-7   # and the frugal equilibrium approaches n c_min
passed("Theorem 3(i) (nothing does better)")

# Theorem 3(iv): a one-way loop needs every member
for m in (2, 3, 4, 5, 6):
    N = [[(i + 1) % m, m] for i in range(m)] + [[0]]
    al = [1]*m + [2]; k = [1]*(m + 1)
    size = min(r for r in range(m + 2) for D in itertools.combinations(range(m + 1), r)
               if program(N, al, k, set(D))[0] <= 1 + 1e-9)
    assert size == m
passed("Theorem 3(v), change of rules (one-way observation)")

# Proposition 4: welfare under strong pressure
for _ in range(100):
    n, N, al, k, D = draw(low=8, high=10)
    g = rng.uniform(0, .05); theta = 1e7; K = 1 + g*(n + 1)
    V = values(N, al, k, D, theta/(1 + g))[0]; Q = V.sum()/K; q = (V - g*Q)/(1 + g)
    W = al @ q - .5*q @ q - g*Q*Q - (theta*k*(q - references(N, q, D))**2).sum()/2
    c = program(N, al, k, D)[0]; co = al.mean()*K/(1 + 2*g*n)
    Wbar = n*al.mean()**2/(2*(1 + 2*g*n))
    assert abs(W - (Wbar - n*(1 + 2*g*n)/(2*K*K)*(c - co)**2)) < 1e-4
passed("Proposition 4 (welfare)")

# Proposition 3: congestion only rescales
for _ in range(150):
    n, N, al, k, D = draw(low=4, high=10)
    g = rng.uniform(.3, 1.0); K = 1 + g*(n + 1); theta = 1e6
    V = values(N, al, k, D, theta/(1 + g))[0]; Q = V.sum()/K; q = (V - g*Q)/(1 + g)
    assert q.min() > 0 and abs(q.sum() - Q) < 1e-8
    br = np.maximum(0, (al - g*(Q - q) + theta*k*references(N, q, D))/(1 + 2*g + theta*k))
    assert np.abs(br - q).max() < 1e-8 and np.abs(K*q - program(N, al, k, D)[0]).max() < 1e-3
passed("Proposition 3 (congestion only rescales)")

# Corollary 1: smooth rules (power means) give one norm, set by the stationary distribution
worst=[0,0]
for _ in range(30):
    n=int(rng.integers(3,6)); N=[{(i+1)%n} for i in range(n)]
    for i in range(n):
        for j in range(n):
            if i!=j and rng.random()<.3: N[i].add(j)
    N=[sorted(s) for s in N]; al=rng.uniform(8,10,n); k=rng.uniform(.5,2,n); b=rng.choice([-1.,1e-6,2.],n); g=.02
    W=np.zeros((n,n))
    for i in range(n): W[i,N[i]]=1/len(N[i])
    nu=np.linalg.solve(np.vstack([(W.T-np.eye(n))[:-1],np.ones(n)]),np.eye(n)[-1]); c=(nu/k)@al/(nu/k).sum()
    q=al/(1+g*(n+1))
    for s,th in enumerate((100.,1000.)):
        for it in range(200000):
            R=np.array([np.mean(q[N[i]]**b[i])**(1/b[i]) for i in range(n)])
            new=(al-g*(q.sum()-q)+th*k*R)/(1+2*g+th*k)
            d=np.abs(new-q).max(); q=new
            if d<1e-11: break
        worst[s]=max(worst[s],np.abs(q*(1+g*(n+1))-c).max())
assert worst[1] < 3e-3 and worst[1] < worst[0]/5, worst
passed("Corollary 1 (smooth rules, one norm)")

# Theorem 3(i) and (iii): removing links
for _ in range(150):
    n, N, al, k, _D = draw()
    best, cyc = decisive(N, al, k)
    cut = [list(x) for x in N]
    for pos, i in enumerate(cyc):
        cut[i] = [cyc[(pos + 1) % len(cyc)]]
    for t in (.5, 5, 500):
        low = values(N, al, k, set(range(n)), t)[0].sum()
        some = [sorted(rng.choice(N[i], size=int(rng.integers(1, len(N[i]) + 1)), replace=False)) for i in range(n)]
        assert values(some, al, k, set(), t)[0].sum() >= low - 1e-8
    V = values(cut, al, k, set(), 1e7)[0]
    assert np.abs(V - best).max() < 1e-4
passed("Theorem 3(i) and (iii) with links removed")

# Theorem 3(ii) and (iii) when the other users follow smooth rules (power means) or are frugal
def mixed_eq(N, al, k, power, theta, g):
    """power[i] is None for a frugal user, else the exponent of his power mean."""
    q = al/(1 + g*(len(al) + 1))
    for _ in range(400000):
        R = np.array([q[N[i]].min() if power[i] is None else np.mean(q[N[i]]**power[i])**(1/power[i])
                      for i in range(len(al))])
        new = (al - g*(q.sum() - q) + theta*k*R)/(1 + 2*g + theta*k)
        if np.abs(new - q).max() < 1e-11:
            return new
        q = new
    raise RuntimeError("no convergence")

for _ in range(20):
    n, N, al, k, _D = draw(low=8, high=10)
    g = .02; best, cyc = decisive(N, al, k)
    power = [None if rng.random() < .4 else rng.choice([-1., 1., 2.]) for i in range(n)]
    changed = list(power); cut = [list(x) for x in N]
    for pos, i in enumerate(cyc):
        changed[i] = None                                 # (ii): frugal members
        cut[i] = [cyc[(pos + 1) % len(cyc)]]              # (iii): keep only the next link
    for net, rules in ((N, changed), (cut, power)):
        near = [np.abs(mixed_eq(net, al, k, rules, theta, g)*(1 + g*(n + 1)) - best).max()
                for theta in (100, 1000)]
        assert near[1] < 0.02 and near[1] <= near[0] + 1e-8, near
passed("Theorem 3(ii)-(iii) with smooth or frugal users outside the cycle")

# Theorem 3(v): over ALL policies (average or frugal, any observed sets), at least m users change
for m in (2, 3, 4):
    N = [[(i + 1) % m, m] for i in range(m)] + [[0]]; al = [1]*m + [2]; n = m + 1
    options = []
    for i in range(n):
        o = []
        for size in range(1, len(N[i]) + 1):
            for seen in itertools.combinations(N[i], size):
                for frugal in ((False, True) if size > 1 else (False,)):
                    o.append((list(seen), frugal, frugal or size < len(N[i])))
        options.append(o)
    fewest = n + 1
    for policy in itertools.product(*options):
        changed = sum(p[2] for p in policy)
        if changed >= fewest:
            continue
        V = values([p[0] for p in policy], al, np.ones(n), {i for i, p in enumerate(policy) if p[1]}, 2e4)[0]
        if V.sum()/n < 1.001:                     # total use reaches n c_min / K
            fewest = changed
    assert fewest == m, (m, fewest)
passed("Theorem 3(v) over all policies, rules and links")
# Proposition 6: costs need not be quadratic (convex use cost, smooth non-quadratic penalty)
from scipy.optimize import brentq
def general_eq(N, al, k, D, theta, cost, dD, q0):
    q = q0.copy()
    for _ in range(20000):
        R = references(N, q, D)
        new = np.array([brentq(lambda x: al[i] - cost(x, q.sum() - q[i] + x) - theta*k[i]*dD(x - R[i]),
                               -20, 60, xtol=1e-13) for i in range(len(al))])
        if np.abs(new - q).max() < 1e-10:
            return new
        q = (q + new)/2
    raise RuntimeError("no convergence")

marginal = lambda q, Q: q + (0.1*q**2 + 0.01*Q**1.5 if q > 0 and Q > 0 else 0)
penalty_slope = lambda x: np.sinh(x) + 0.5*(np.exp(x) - 1 - x)
for _ in range(25):
    n, N, al, k, D = draw(low=8, high=10)
    c = program(N, al, k, D)[0]
    level = brentq(lambda v: marginal(v, n*v) - c, 1e-6, 30)
    q = np.full(n, level); gaps = []
    for theta in (10, 100, 1000):
        q = general_eq(N, al, k, D, theta, marginal, penalty_slope, q); gaps.append(np.abs(q - level).max())
    assert gaps[2] < 0.01 and gaps[2] <= gaps[0] + 1e-12, gaps
passed("Proposition 6 (costs need not be quadratic)")

# Proposition 7: when only excess is sanctioned, a single norm is that of the least needy user
def restraint(N, al, k, D, theta, g):
    q = al/(1 + g*(len(al) + 1))
    for _ in range(400000):
        R = np.array([q[N[i]].min() if i in D else q[N[i]].mean() for i in range(len(al))])
        free = (al - g*(q.sum() - q))/(1 + 2*g)
        new = np.where(free <= R, free, (al - g*(q.sum() - q) + theta*k*R)/(1 + 2*g + theta*k))
        if np.abs(new - q).max() < 1e-11:
            return new
        q = (q + new)/2
    raise RuntimeError("no convergence")

for _ in range(30):
    n, N, al, k, D = draw(low=8, high=10)
    g = .02; K = 1 + g*(n + 1)
    near = [np.abs(K*restraint(N, al, k, D, theta, g) - al.min()).max() for theta in (50, 500)]
    assert near[1] < 0.2 and near[1] <= near[0] + 1e-8, near
passed("Proposition 7 (restraint: the least needy user sets a single norm)")

print("All checks passed.")
