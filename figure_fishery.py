"""Figure of the lake fishery (Example 2): six skippers around a lake, each observing the two next to him.
Run: python figure_fishery.py"""
from pathlib import Path
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT=Path(__file__).resolve().parent/"figures"; OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family":"serif","mathtext.fontset":"cm","font.size":8,"pdf.fonttype":42,
    "axes.linewidth":0.6,"legend.fontsize":7,"legend.frameon":False})
BLUE,ORANGE,GREY="#0072B2","#E69F00","#BBBBBB"
PAD=3.0   # space between a node and its label, in points
AL=np.array([10,9,5,4,9,10.]); G=0.5; RING=[[(i-1)%6,(i+1)%6] for i in range(6)]

def equilibrium(frugal,th,q0=None):
    """Damped best replies; users in `frugal` look at the least busy neighbour, the others at the average."""
    q=np.full(6,.5) if q0 is None else q0
    for _ in range(400000):
        R=np.array([q[RING[i]].min() if i in frugal else q[RING[i]].mean() for i in range(6)])
        br=np.maximum(0,(AL-G*(q.sum()-q)+th*R)/(1+2*G+th))
        if np.abs(br-q).max()<1e-11: return br
        q=(q+br)/2
    raise RuntimeError(f"no convergence at theta={th}")

def threshold(frugal,boat):
    lo,hi=0.,50.
    for _ in range(35):
        mid=(lo+hi)/2; lo,hi=(lo,mid) if equilibrium(frugal,mid)[boat]>1e-9 else (mid,hi)
    return hi

CASES=[("(a) all look at the average",(),[1/6]*6),
       ("(b) the canoes look at the least busy",(2,3),[0,0,.5,.5,0,0])]
fig=plt.figure(figsize=(6.4,4.6)); gs=fig.add_gridspec(2,2,height_ratios=[1,1.15])
ang=np.deg2rad([150,90,30,-30,-90,-150])
pos=[(1.45*np.cos(a),np.sin(a)) for a in ang]
T=np.logspace(-2,3,160)
for col,(title,frugal,weights) in enumerate(CASES):
    ax=fig.add_subplot(gs[0,col])
    ax.add_patch(matplotlib.patches.Ellipse((0,0),2.0,1.25,color="#DCEBF5",zorder=0))
    ax.text(0,0,"lake",ha="center",va="center",fontsize=7,color="0.4")
    for i in range(6): ax.plot(*zip(pos[i],pos[(i+1)%6]),color="0.6",lw=1,zorder=1)
    for i,(p,m) in enumerate(zip(pos,weights)):
        canoe=AL[i]<6; col_=GREY if m==0 else (BLUE if canoe else ORANGE)
        ax.scatter(*p,s=110+600*m,marker="s" if canoe else "o",color=col_,zorder=3)
        ax.text(*p,str(i+1),ha="center",va="center",color="k" if m==0 else "w",fontsize=7,zorder=4)
        # label at the same distance PAD (in points) from the edge of every node, whatever its size
        side=int(np.sign(round(p[0],6))); vert=int(np.sign(round(p[1],6))) if side==0 else 0
        gap=np.sqrt(110+600*m)/2+PAD
        ax.annotate(rf"$\alpha={AL[i]:g}$"+"\n"+("0" if m==0 else ("1/6" if m<.2 else "1/2")),p,
                    xytext=(side*gap,vert*gap),textcoords="offset points",fontsize=6.5,
                    ha={-1:"right",0:"center",1:"left"}[side],va={-1:"top",0:"center",1:"bottom"}[vert])
    ax.set_title(title,fontsize=8); ax.set_xlim(-2.5,2.5); ax.set_ylim(-1.65,1.65); ax.axis("off")
    q=None; Q=[]
    for t in T:
        q=equilibrium(frugal,t,q); Q.append(q)
    Q=np.array(Q); ax=fig.add_subplot(gs[1,col])
    for i,c,ls,mk,lab in ((0,ORANGE,"-","o","boats 1 and 6"),(1,ORANGE,":","^","boats 2 and 5"),
                          (2,BLUE,"--","s","canoe 3"),(3,BLUE,"-.","D","canoe 4")):
        ax.plot(T,Q[:,i],color=c,ls=ls,lw=1.3,marker=mk,ms=3.2,mfc="white" if i in (1,2) else c,
                markevery=(8+9*i,40),label=lab)
    t3=threshold(frugal,2); ax.axvline(t3,color="0.6",lw=0.7,ls=":")
    ax.set_xscale("log"); ax.set_ylim(-0.1,4.3); ax.grid(alpha=.25); ax.legend(loc="upper right",ncol=2)
    ax.set_xlabel(r"social pressure $\theta$")
    if col==0: ax.set_ylabel(r"days at sea $q_i^*$")
    print(title,"limit",Q[-1].round(3),"total",Q[-1].sum().round(3),"canoe 3 fishes above",round(t3,3),
          "canoe 4 above",round(threshold(frugal,3),3))
fig.tight_layout(); fig.savefig(OUT/"fig_fishery.pdf")
