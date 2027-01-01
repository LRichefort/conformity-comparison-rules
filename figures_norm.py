"""Figures 1 and 2 of 'Who Sets the Norm in the Commons?'. Run: python figures_norm.py (needs numpy, matplotlib)."""
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from common import *
OUT=Path(__file__).resolve().parent/"figures"; OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family":"serif","mathtext.fontset":"cm","font.size":8,"pdf.fonttype":42,"axes.linewidth":0.6,
    "legend.fontsize":7,"legend.frameon":False})
BLUE,ORANGE,GREY,RED,GREEN="#0072B2","#E69F00","#BBBBBB","#D55E00","#009E73"
# ---- Figure: who sets the norm on the canal ----
# A plain line is mutual observation. Where one direction is removed, both arrows are drawn:
# an arrow from j to i means that i observes j; the crossed, dashed one is removed. Removing these
# links, with all farmers average, has the same effect as making two farmers frugal (panel b or c).
def line(ax,mu,frugal,cut,title,res):
    for i in range(5):
        if not any({j,k}=={i,i+1} for j,k in cut):
            ax.plot([i,i+1],[0,0],color="0.6",lw=1,zorder=1); continue
        for j,k,h in ((i,i+1,0.16),(i+1,i,-0.16)):        # k observes j
            off=(j,k) in cut; s=1 if k>j else -1
            ax.annotate("",xy=(k-0.2*s,h),xytext=(j+0.2*s,h),zorder=1,
                arrowprops=dict(arrowstyle="-|>",color=RED if off else "0.45",lw=0.9,mutation_scale=8,
                                linestyle=(0,(2,2)) if off else "-",shrinkA=0,shrinkB=0,
                                connectionstyle="arc3,rad=-0.18"))
            if off: ax.plot((j+k)/2,h*1.55,marker="x",color=RED,ms=5,mew=1.4,zorder=2)
    for i,(a,m) in enumerate(zip(CANAL_A,mu)):
        ax.scatter(i,0,s=90+700*m,marker="v" if i in frugal else "o",color=BLUE if m>0 else GREY,zorder=3)
        ax.text(i,0,str(i+1),ha="center",va="center",color="w" if m>0 else "k",fontsize=7,zorder=4)
        ax.text(i,-0.72,rf"$\alpha={a:g}$",ha="center",fontsize=7)
        ax.text(i,0.55,"0" if m==0 else f"{m:.2f}",ha="center",fontsize=7,color=BLUE if m>0 else "0.45")
    ax.text(-0.45,1.0,title,ha="left"); ax.text(5.45,1.0,res,ha="right"); ax.set_xlim(-0.5,5.5); ax.set_ylim(-0.85,1.3); ax.axis("off")
fig,axs=plt.subplots(3,1,figsize=(5.6,4.2))
line(axs[0],[.1,.2,.2,.2,.2,.1],[],[],"(a) Status quo: all farmers are average users",r"$c=8.45$, total use $29.82$")
line(axs[1],[0,0,.5,.5,0,0],[2,3],[],"(b) Change two rules: farmers 3 and 4 turn frugal",r"$c=7.25$, total use $25.59$")
line(axs[2],[0,0,.5,.5,0,0],[],[(1,2),(4,3)],"(c) Or cut two links: all remain average users",r"$c=7.25$, total use $25.59$")
# in (c) the two informed farmers are circles, and keep the size that goes with their weight
fig.tight_layout(h_pad=0.3); fig.savefig(OUT/"fig_core.pdf"); plt.close(fig)
# ---- Figure: two villages ----
T=np.logspace(-2,3,120)
fig=plt.figure(figsize=(6.4,4.3)); gs=fig.add_gridspec(2,2,height_ratios=[0.75,1.25])
ax=fig.add_subplot(gs[0,:])
pos=[(0,0.7),(1.1,1.4),(1.1,0),(2.0,0.7),(3.4,0.7),(4.3,1.4),(4.3,0),(5.4,0.7)]
for i in range(8):
    for j in V[i]:
        if j>i: ax.plot(*zip(pos[i],pos[j]),color="0.6",lw=1,zorder=1)
off=[(-0.24,0),(0,0.33),(0,-0.39),(0,0.33),(0,0.33),(0,0.33),(0,-0.39),(0.24,0)]
for i,p in enumerate(pos):
    ax.scatter(*p,s=170,marker="o" if i<4 else "s",color=ORANGE if i<4 else BLUE,zorder=3)
    ax.text(*p,str(i+1),ha="center",va="center",color="w",fontsize=7,zorder=4)
    ax.text(p[0]+off[i][0],p[1]+off[i][1],rf"${V_A[i]}$",ha="center",va="center",fontsize=7)
ax.text(1.0,2.05,"Village A (circles)",ha="center"); ax.text(4.4,2.05,"Village B (squares)",ha="center")
ax.set_xlim(-0.5,5.9); ax.set_ylim(-0.55,2.25); ax.axis("off")
for k,(kind,title) in enumerate((("mean","(a) everyone compares with the average"),("med","(b) everyone compares with the median"))):
    ax=fig.add_subplot(gs[1,k]); Q=np.array([eq(V,[kind]*8,V_A,.05,t) for t in T])
    for i in range(8): ax.plot(T,Q[:,i],color=ORANGE if i<4 else BLUE,ls="-" if i<4 else "--",lw=1.1,marker="o" if i<4 else "s",ms=3.5,mfc=ORANGE if i<4 else "white",markevery=(6+4*(i%4),30))
    ax.set_xscale("log"); ax.set_ylim(3,8.8); ax.set_title(title,fontsize=8); ax.set_xlabel(r"social pressure $\theta$"); ax.grid(alpha=.25)
    if k==0: ax.set_ylabel(r"water pumped $q_i^*$")
fig.tight_layout(); fig.savefig(OUT/"fig_villages.pdf"); plt.close(fig)
