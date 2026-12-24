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
