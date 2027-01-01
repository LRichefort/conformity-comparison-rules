import numpy as np
def pattern(nb,kind,q):
    n=len(q); P=np.zeros((n,n))
    for i in range(n):
        if kind[i]=="min": P[i,min(nb[i],key=lambda j:(q[j],j))]=1
        elif kind[i]=="med":
            o=sorted(nb[i],key=lambda j:(q[j],j)); m=len(o)
            if m%2: P[i,o[m//2]]=1
            else: P[i,o[m//2-1]]=P[i,o[m//2]]=.5
        else: P[i,nb[i]]=1/len(nb[i])
    return P
def eq(nb,kind,a,g,th):
    n=len(a); a=np.asarray(a,float); q=a.copy()
    for _ in range(200):
        P=pattern(nb,kind,q)
        new=np.linalg.solve((1+g+th)*np.eye(n)+g*np.ones((n,n))-th*P,a)
        res=(1+g+th)*new-(a-g*new.sum()+th*pattern(nb,kind,new)@new)
        if np.abs(res).max()<1e-12*(1+th)*max(1.0,np.abs(a).max()): return new
        q=new
    raise RuntimeError("no convergence")
def weights(nb,kind,a,g,th):
    n=len(a); q=eq(nb,kind,a,g,th); lam=th/(1+g+th); P=pattern(nb,kind,q)
    return q,(1-lam)/n*np.ones(n)@np.linalg.inv(np.eye(n)-lam*P)
CANAL=[[1],[0,2],[1,3],[2,4],[3,5],[4]]; CANAL_A=[10,9,7,7.5,9,9.5]
V=[[j for j in range(4) if j!=i] for i in range(4)]+[[j for j in range(4,8) if j!=i] for i in range(4,8)]
V[3]=V[3]+[4]; V[4]=[3]+V[4]; V_A=[11,10,10,9,8,7,7,6]

# ---- directed networks, unequal sensitivities k_i (Sections 4 to 7) ----
from scipy.optimize import linprog

def arcs_of(N):
    return [(i, j) for i in range(len(N)) for j in N[i]]

def program(N, al, k, D):
    """c(D) and the limit weights pi: program (5), after the change of variable g = f / sum(omega mu)."""
    n = len(al); w = 1/np.asarray(k, float); arcs = arcs_of(N)
    A = [[(a == i) - (d == i) for a, d in arcs] for i in range(n)]; b = [0]*n
    A.append([w[a] for a, d in arcs]); b.append(1)
    for i in range(n):
        if i not in D:
            for j in N[i][1:]:
                A.append([(a == i and d == j) - (a == i and d == N[i][0]) for a, d in arcs]); b.append(0)
    r = linprog([w[a]*al[a] for a, d in arcs], A_eq=np.array(A, float), b_eq=b, bounds=(0, None), method="highs")
    assert r.status == 0, r.message
    pi = np.zeros(n)
    for x, (a, d) in zip(r.x, arcs):
        pi[a] += w[a]*x
    return r.fun, pi

def references(N, x, D, eps=0.0):
    """Frugal users (in D): (1-eps) minimum + eps mean. Others: mean."""
    return np.array([(1-eps)*x[N[i]].min() + eps*x[N[i]].mean() if i in D else x[N[i]].mean()
                     for i in range(len(N))])

def soft_min(x, kappa):
    m = x.min()
    return m - kappa*np.log(np.mean(np.exp(-(x - m)/kappa)))

def relative_values(al, k, rho, iterations=200000):
    """Solve alpha + k (rho(h) - h) = c, with min h = 0, by damped iteration."""
    al = np.asarray(al, float); k = np.asarray(k, float); h = np.zeros(len(al)); step = 0.5/k.max()
    for _ in range(iterations):
        d = al + k*(rho(h) - h)
        new = h + step*(d - d[0]); new -= new.min()
        if np.abs(new - h).max() < 1e-13:
            break
        h = new
    d = al + k*(rho(h) - h)
    assert d.max() - d.min() < 1e-8, "relative value iteration did not converge"
    return d.mean(), h

def values(N, al, k, D, t):
    """V = (1+g) q + g Q solves (1 + t k) V = alpha + t k R(V), t = theta/(1+g). Policy iteration."""
    al = np.asarray(al, float); k = np.asarray(k, float); n = len(al); V = al.copy()
    for _ in range(500):
        P = np.zeros((n, n))
        for i in range(n):
            if i in D:
                P[i, min(N[i], key=lambda j: (V[j], j))] = 1
            else:
                P[i, N[i]] = 1/len(N[i])
        new = np.linalg.solve(np.diag(1 + t*k) - np.diag(t*k) @ P, al)
        if np.abs(new - V).max() < 1e-12:
            return new, P
        V = new
    raise RuntimeError("policy iteration did not converge")
