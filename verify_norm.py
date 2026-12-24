"""Numerical checks of 'Who Sets the Norm in the Commons?'. Run: python verify_norm.py (needs numpy, scipy, networkx)."""
import numpy as np, networkx as nx
from scipy.optimize import linprog
from common import *
rng=np.random.default_rng(7)
def graph(n):
    while True:
        G=nx.gnp_random_graph(n,rng.uniform(.3,.7),seed=int(rng.integers(10**9)))
        if nx.is_connected(G): return [sorted(G[i]) for i in range(n)]
def lp(nb,D,a):
    n=len(a); E=[(i,j) for i in range(n) for j in nb[i]]; m=len(E); A=[]; b=[]
    for i in range(n):
        A.append([(e[0]==i)*1.-(e[1]==i)*1. for e in E]); b.append(0)
        if i not in D:
            for j in nb[i][1:]:
                r=np.zeros(m); r[E.index((i,j))]=1; r[E.index((i,nb[i][0]))]-=1; A.append(r); b.append(0)
    A.append(np.ones(m)); b.append(1)
    s=linprog([a[e[0]] for e in E],A_eq=np.array(A),b_eq=b,bounds=(0,None),method="highs")
    return s.fun,np.array([sum(s.x[k] for k,e in enumerate(E) if e[0]==i) for i in range(n)])
e1=e2=0; low=np.inf
for _ in range(500):
    n=int(rng.integers(3,8)); nb=graph(n); D=[i for i in range(n) if rng.random()<.5]; k=["min" if i in D else "mean" for i in range(n)]
    a=rng.uniform(8,10,n); g=rng.uniform(0,.05); th=rng.uniform(0,40); K=1+g*(n+1)
    q,mu=weights(nb,k,a,g,th); e1=max(e1,abs(q.sum()-n*mu@a/K),abs(mu.sum()-1)); low=min(low,(mu-(1-th/(1+g+th))/n).min())
    q=eq(nb,k,a,g,1e6); e2=max(e2,abs(q.sum()*K/n-lp(nb,D,a)[0]))
print(f"Theorem 2(i): error in Q = n mu.a / K {e1:.1e}; smallest mu - (1-lambda)/n {low:.1e}")
print(f"Theorem 2(ii): largest gap between the linear program and the equilibrium at theta=1e6: {e2:.1e}")
cnt=bad=0
while cnt<500:
    n=int(rng.integers(4,8)); nb=graph(n); D=[i for i in range(n) if rng.random()<.35]
    H=nx.Graph(); H.add_nodes_from(i for i in range(n) if i not in D); H.add_edges_from((i,j) for i in H.nodes for j in nb[i] if j in H.nodes)
    if any(j in D for i in D for j in nb[i]) or len(H)==0 or not nx.is_connected(H): continue
    cnt+=1; bad+=lp(nb,D,rng.uniform(1,10,n))[1].min()<=1e-10
print("Proposition 3:",cnt,"cases,",bad,"violations")
for D in ([],[2],[2,3],list(range(6))):
    c,mu=lp(CANAL,D,CANAL_A); print("canal, frugal",[i+1 for i in D],"c",round(c,3),"weights",mu.round(3),"total use",round(6*c/1.7,2))
for k in ("mean","med"):
    for th in (0,1,100,10000):
        q=eq(V,[k]*8,V_A,.05,th); print("villages",k,th,"gap",round(q[:4].min()-q[4:].max(),3),"total",round(q.sum(),3))
ed=[(1,2),(1,3),(1,4),(1,5),(1,6),(2,3),(2,5),(3,5),(3,6),(5,6)]
nb=[sorted([j-1 for i,j in ed if i-1==v]+[i-1 for i,j in ed if j-1==v]) for v in range(6)]; a=[5.67,7.89,9.18,2.36,9.4,1.05]
for D in ([3,4,6],[3,4,5,6]):
    c,mu=lp(nb,[i-1 for i in D],a); print("footnote, frugal",D,"c",round(c,3),"weights",mu.round(3))
