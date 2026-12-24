"""Figures of 'Who Sets the Norm in the Commons?'. Run: python figures_norm.py (needs numpy, matplotlib)."""
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *
plt.rcParams.update({"font.family":"serif","mathtext.fontset":"cm","font.size":8,"pdf.fonttype":42,"axes.linewidth":0.6,
    "legend.fontsize":7,"legend.frameon":False})
BLUE,ORANGE,GREY,RED,GREEN="#0072B2","#E69F00","#BBBBBB","#D55E00","#009E73"
# ---- Figure: who sets the norm on the canal ----
def line(ax,mu,frugal,title,res):
    ax.plot([0,5],[0,0],color="0.6",lw=1,zorder=1)
    for i,(a,m) in enumerate(zip(CANAL_A,mu)):
        ax.scatter(i,0,s=90+900*m,marker="v" if i in frugal else "o",color=BLUE if m>0 else GREY,zorder=3)
        ax.text(i,0,str(i+1),ha="center",va="center",color="w" if m>0 else "k",fontsize=7,zorder=4)
        ax.text(i,-0.62,rf"$\alpha={a:g}$",ha="center",fontsize=7)
        ax.text(i,0.55,"0" if m==0 else f"{m:.2f}",ha="center",fontsize=7,color=BLUE if m>0 else "0.45")
    ax.text(-0.45,1.0,title,ha="left"); ax.text(5.45,1.0,res,ha="right"); ax.set_xlim(-0.5,5.5); ax.set_ylim(-0.8,1.3); ax.axis("off")
fig,axs=plt.subplots(3,1,figsize=(5.6,3.9))
line(axs[0],[.1,.2,.2,.2,.2,.1],[],"(a) Everyone is shown the average",r"$c=8.45$, total use $29.82$")
line(axs[1],[0,0,1/6,1/3,1/3,1/6],[2],"(b) User 3 is shown the minimum",r"$c=8.25$, total use $29.12$")
line(axs[2],[0,0,.5,.5,0,0],[2,3],"(c) Users 3 and 4 are shown the minimum",r"$c=7.25$, total use $25.59$")
fig.tight_layout(h_pad=0.4); fig.savefig("fig_core.pdf"); plt.close(fig)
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
fig.tight_layout(); fig.savefig("fig_villages.pdf"); plt.close(fig)
# ---- Figure: influence weights at every intensity ----
fig,axs=plt.subplots(1,2,figsize=(6.4,2.6),sharey=True)
for ax,kind,title in zip(axs,(["mean"]*6,["mean","mean","min","min","mean","mean"]),("(a) all are shown the average","(b) users 3 and 4 are shown the minimum")):
    M=np.array([weights(CANAL,kind,CANAL_A,.1,t)[1] for t in T])
    for users,col,ls,mk,mfc,off_,lab in (((0,5),GREEN,":","^",GREEN,4,"users 1 and 6"),((1,4),ORANGE,"--","s","white",12,"users 2 and 5"),((2,3),BLUE,"-","o",BLUE,20,"users 3 and 4")):
        ax.plot(T,M[:,users[0]],color=col,ls=ls,lw=1.5,label=lab,marker=mk,ms=4,mfc=mfc,markevery=(off_,24))
    ax.axhline(1/6,color="0.7",lw=0.7); ax.set_xscale("log"); ax.set_title(title,fontsize=8); ax.set_xlabel(r"social pressure $\theta$"); ax.grid(alpha=.25)
axs[0].set_ylabel(r"weight $\mu_i(\theta)$ of each user"); axs[1].legend(loc="upper left")
fig.tight_layout(); fig.savefig("fig_weights.pdf"); plt.close(fig)
