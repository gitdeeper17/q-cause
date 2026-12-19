import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, Polygon, FancyArrow
import numpy as np, json
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.edgecolor":"#2B2B3A","axes.linewidth":1.1,"mathtext.fontset":"dejavusans"})
INK="#14395B"; TEAL="#117A76"; ORG="#E08A00"; RED="#B3261E"; BLU="#2F6DB5"; GRY="#5B6070"; GRID="#D6D9E0"
LTEAL="#DDF1EE"; LORG="#FCEBCB"; LRED="#F7D9D6"; LBLU="#DCE7F7"; LG="#F1F4F9"
def save(fig,n): fig.savefig(f"figures/{n}.png",dpi=300,bbox_inches="tight",pad_inches=0.15,facecolor="white"); plt.close(fig)
def canvas(w,h,xl,yl):
    fig,ax=plt.subplots(figsize=(w,h),facecolor="white"); ax.set_xlim(0,xl); ax.set_ylim(0,yl); ax.axis("off"); return fig,ax
def box(ax,x,y,w,h,txt="",ec=INK,fc="white",fs=10,bold=False,tc="black",lw=1.8,ls="-"):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.02,rounding_size=0.12",fc=fc,ec=ec,lw=lw,ls=ls))
    if txt: ax.text(x+w/2,y+h/2,txt,ha="center",va="center",fontsize=fs,fontweight="bold" if bold else "normal",color=tc,linespacing=1.3)
def arr(ax,p,q,c="#444",lw=1.8,ls="-"): ax.add_patch(FancyArrowPatch(p,q,arrowstyle="-|>",mutation_scale=15,color=c,lw=lw,ls=ls,shrinkA=0,shrinkB=0))
def title(ax,x,y,t,fs=13.5): ax.text(x,y,t,ha="center",fontsize=fs,color=INK,fontweight="bold")
def axes(w=8.6,h=5.3,g="y"):
    fig,ax=plt.subplots(figsize=(w,h),facecolor="white"); ax.set_facecolor("white"); ax.grid(axis=g,color=GRID,lw=0.9,zorder=0); ax.set_axisbelow(True)
    for s in ("top","right"): ax.spines[s].set_visible(False)
    return fig,ax

# ------------ data exactly as provided ------------
H=[0.5,0.9,1.0,1.1,1.5]; E_T=[-1.0636,-1.2179,-1.2769,-1.3452,-1.6721]; M_T=[0.0052,0.0191,0.0249,0.0304,0.0435]
D=[0.0,0.25,0.5,0.75,1.0,1.25,1.5,1.75,2.0,2.25,2.5]
E_X=[-1.2879,-1.3976,-1.5191,-1.6518,-1.7958,-1.9512,-2.1183,-2.2970,-2.4867,-2.6863,-2.8944]
M_X=[0.1667,0.1950,0.2302,0.2739,0.3276,0.3917,0.4641,0.5401,0.6131,0.6782,0.7328]
R2={"phi":(-0.203,-0.005),"random_phi":(-0.154,-0.031),"symmetry_structure":(0.041,0.220),"zz_raw":(0.099,0.099)}
assert len(H)==5 and len(D)==11 and len(M_X)==11 and len(D)-2==9
json.dump({"loo_floor":1-(9/8)**2,"max_ratio":M_X[-1]/M_T[-1],"min_ratio":M_X[0]/M_T[-1],"span_ratio":(M_X[-1]-M_X[0])/(M_T[-1]-M_T[0])},open("derived.json","w"),indent=1)
print(json.load(open("derived.json")))

# F01 program map
fig,ax=canvas(12.4,6.6,12.4,6.6); title(ax,6.2,6.3,"Q-CAUSE as an open research program")
cols=[("Systems","Hamiltonian families,\nparameters, sizes",TEAL,LTEAL),("Representations","unsupervised or\nsupervised encoders",BLU,LBLU),("Transfer tests","frozen encoders probed\non a target family",ORG,LORG),("Attribution","which factors explain\nsuccess or failure",INK,LG)]
for i,(t,d,c,f) in enumerate(cols):
    x=0.4+i*3.0; box(ax,x,3.9,2.6,1.6,t+"\n"+d,c,f,10.4,True)
    if i<3: arr(ax,(x+2.6,4.7),(x+3.0,4.7),GRY)
ax.text(6.2,5.85,"layers of the framework",ha="center",fontsize=10,color=GRY,style="italic")
box(ax,0.4,1.6,5.3,1.5,"EXP-01  (this report)\nTFIM-trained VAE, linear probe on 1D XXZ, N = 12\nresult: strong negative within the tested protocol",TEAL,TEAL,10,True,"white")
box(ax,6.1,1.6,2.9,1.5,"EXP-02 ...\nanticipated",GRY,"white",10.5,True,GRY,1.8,"--")
box(ax,9.3,1.6,2.7,1.5,"EXP-0n\nopen to other\nresearchers",GRY,"white",10.2,True,GRY,1.8,"--")
for x in (3.05,7.55,10.65): arr(ax,(x,3.1),(x,3.9),GRY,1.3,"--")
ax.text(6.2,0.85,"Each experiment is bounded and self-contained; the program is the sequence of experiments, not any single outcome.",ha="center",fontsize=10,color=INK,style="italic")
save(fig,"Figure_01_ProgramMap")

# F02 transfer matrix
fig,ax=canvas(9.6,6.2,9.6,6.2); title(ax,4.8,5.9,"Source-to-target transfer matrix across Hamiltonian families")
fams=["TFIM","XXZ","other family A","other family B"]
ax.text(0.9,4.9,"source (train)",ha="center",fontsize=9.6,color=GRY,rotation=90,va="center")
ax.text(5.6,5.45,"target (probe, no retraining)",ha="center",fontsize=9.6,color=GRY)
for j,f in enumerate(fams): ax.text(3.0+j*1.7,5.05,f,ha="center",fontsize=9.2,fontweight="bold",color=INK)
for i,f in enumerate(fams):
    ax.text(1.55,4.2-i*1.0,f,ha="right",va="center",fontsize=9.4,fontweight="bold",color=INK)
    for j in range(4):
        x=2.2+j*1.7; y=3.85-i*1.0
        if i==j: ax.add_patch(Rectangle((x,y),1.6,0.85,fc="#EEF0F4",ec=GRID,lw=1.2)); ax.text(x+0.8,y+0.42,"same family",ha="center",va="center",fontsize=8.2,color=GRY)
        elif (i,j)==(0,1): ax.add_patch(Rectangle((x,y),1.6,0.85,fc=TEAL,ec=INK,lw=2.2)); ax.text(x+0.8,y+0.42,"EXP-01\ncompleted",ha="center",va="center",fontsize=9.4,fontweight="bold",color="white")
        else: ax.add_patch(Rectangle((x,y),1.6,0.85,fc="white",ec=GRY,lw=1.2,ls="--")); ax.text(x+0.8,y+0.42,"open",ha="center",va="center",fontsize=9,color=GRY)
ax.text(4.8,0.1,"Only one off-diagonal cell has been measured. The families named other A and B are placeholders for future work.",ha="center",fontsize=9.2,color=INK,style="italic")
save(fig,"Figure_02_TransferMatrix")

# F03 pipeline (redraw of original figure 5)
fig,ax=canvas(12.6,7.4,12.6,7.4); title(ax,6.3,7.1,"EXP-01 pipeline in six stages")
S=[("STAGE 1: TFIM training data","1D TFIM, N = 12, 5 field values h\nED (Lanczos) ground state\nPauli-Z snapshots\n2000 per parameter",BLU,LBLU,0.3,4.2),
("STAGE 2: VAE training","Encoder q(z|s), MLP (64, 32)\nLatent z, d = 8\nDecoder p(s|z)\nAdam, lr 1e-3, 50 epochs",INK,"#ECE8F7",4.6,4.2),
("STAGE 3: Frozen representation","$\\varphi(s) = \\mu_\\theta(s)$\nencoder output, frozen\nbefore any XXZ evaluation",INK,"#ECE8F7",8.9,4.2),
("STAGE 4: XXZ evaluation","1D XXZ, N = 12, 11 $\\Delta$ values\nheld-out $\\Delta \\in \\{2.25, 2.5\\}$\nRidge probe, leave-one-$\\Delta$-out CV",ORG,LORG,8.9,0.5),
("STAGE 5: Baselines","random $\\varphi$ (control)\nzz_raw (nearest neighbour)\nsymmetry_structure (5 features)\ntarget_trained_oracle (reference)",GRY,LG,4.6,0.5),
("STAGE 6: Statistical decision","Paired bootstrap, B = 5000\nBonferroni one-sided, $\\alpha$ = 0.01\nclassification: STRONG NEGATIVE\ngate E02: BLOCKED",INK,LG,0.3,0.5)]
for t,b,c,f,x,y in S:
    box(ax,x,y,3.5,2.35,"",c,f,10,lw=2.0); ax.text(x+1.75,y+2.0,t,ha="center",va="center",fontsize=9.6,fontweight="bold",color=c); ax.text(x+1.75,y+0.95,b,ha="center",va="center",fontsize=9.0,linespacing=1.45)
arr(ax,(3.8,5.35),(4.6,5.35),GRY); arr(ax,(8.1,5.35),(8.9,5.35),GRY); arr(ax,(10.65,4.2),(10.65,2.85),GRY); arr(ax,(8.9,1.7),(8.1,1.7),GRY); arr(ax,(4.6,1.7),(3.8,1.7),GRY)
save(fig,"Figure_03_Pipeline")

# F04 parameter grid
fig,ax=canvas(12.0,5.6,12.0,5.6); title(ax,6.0,5.3,"Parameter grids and data split")
ax.text(0.2,4.35,"TFIM\nfield h",fontsize=10.5,fontweight="bold",color=BLU,va="center")
ax.plot([1.6,11.6],[4.35,4.35],c=GRID,lw=3,zorder=1)
for h in H:
    x=1.6+(h-0.4)/(1.6-0.4)*10.0; ax.scatter([x],[4.35],s=230,c=BLU,zorder=3,edgecolor="white",lw=1.5); ax.text(x,3.85,f"{h}",ha="center",fontsize=10)
ax.text(6.6,4.85,"5 values; training and validation; 2000 snapshots per value",ha="center",fontsize=9.6,color=GRY)
ax.text(0.2,2.2,"XXZ\nanisotropy $\\Delta$",fontsize=10.5,fontweight="bold",color=ORG,va="center")
ax.plot([1.6,11.6],[2.2,2.2],c=GRID,lw=3,zorder=1)
for d in D:
    x=1.6+d/2.5*10.0; held=d>2.0
    ax.scatter([x],[2.2],s=230,c=RED if held else TEAL,zorder=3,edgecolor="white",lw=1.5,marker="D" if held else "o"); ax.text(x,1.7,f"{d:g}",ha="center",fontsize=10)
ax.add_patch(Rectangle((1.6-0.15,2.65),8.15,0.38,fc=LTEAL,ec=TEAL,lw=1.2)); ax.text(5.6,2.84,"9 training values: leave-one-$\\Delta$-out CV (9 folds), 2000 snapshots each",ha="center",va="center",fontsize=9.2,color=TEAL,fontweight="bold")
ax.add_patch(Rectangle((9.95,2.65),1.85,0.38,fc=LRED,ec=RED,lw=1.2)); ax.text(10.87,2.84,"held out, 1000 each",ha="center",va="center",fontsize=8.6,color=RED,fontweight="bold")
ax.text(6.6,0.75,"Two snapshot arms on every parameter: primary_raw and sign_invariant",ha="center",fontsize=10,color=INK,style="italic")
save(fig,"Figure_04_ParameterGrid")

# F05 VAE architecture
fig,ax=canvas(12.6,5.2,12.6,5.2); title(ax,6.3,4.9,"VAE architecture (latent dimension d = 8)")
layers=[("input s\n12 spins\n$\\pm 1$",12,GRY),("hidden\n64",64,BLU),("hidden\n32",32,BLU),("latent\nd = 8",8,TEAL),("hidden\n32",32,ORG),("hidden\n64",64,ORG),("output\n12",12,GRY)]
xs=np.linspace(1.0,11.6,7)
for (t,n,c),x in zip(layers,xs):
    hgt=0.6+n/64*1.7; ax.add_patch(FancyBboxPatch((x-0.38,2.7-hgt/2),0.76,hgt,boxstyle="round,pad=0.02,rounding_size=0.1",fc=c,ec="#222",lw=1.2,alpha=0.9)); ax.text(x,0.95,t,ha="center",fontsize=9.2,linespacing=1.3)
for a,b in zip(xs[:-1],xs[1:]): arr(ax,(a+0.45,2.7),(b-0.45,2.7),"#444",1.5)
ax.text(2.8,4.3,"encoder",ha="center",fontsize=10.5,fontweight="bold",color=BLU); ax.text(9.4,4.3,"decoder (mirror)",ha="center",fontsize=10.5,fontweight="bold",color=ORG)
ax.text(xs[3],3.7,"$\\varphi(s)=\\mu_\\theta(s)$\nfrozen after training",ha="center",fontsize=9.6,color=TEAL,fontweight="bold")
ax.text(6.3,0.05,"d chosen from {2, 4, 8} on TFIM validation reconstruction; random-$\\varphi$ baseline uses the same architecture with random frozen weights",ha="center",fontsize=8.8,color=GRY,style="italic")
save(fig,"Figure_05_VAEArchitecture")

# F06 magnitude ranges
fig,ax=plt.subplots(figsize=(10,4.6),facecolor="white"); ax.set_facecolor("white"); ax.grid(axis="x",color=GRID,lw=0.9,zorder=0,which="both"); ax.set_axisbelow(True)
for s in ("top","right"): ax.spines[s].set_visible(False)
ax.axvspan(min(M_T),max(M_T),color=LBLU,alpha=0.9,zorder=1); ax.axvspan(min(M_X),max(M_X),color=LORG,alpha=0.9,zorder=1)
ax.scatter(M_T,[1]*5,s=120,c=BLU,zorder=3,edgecolor="white",label="TFIM (h = 0.5 to 1.5)"); ax.scatter(M_X,[0]*11,s=120,c=ORG,zorder=3,edgecolor="white",marker="D",label="XXZ ($\\Delta$ = 0 to 2.5)")
ax.set_xscale("log"); ax.set_xlim(0.004,1.0); ax.set_ylim(-0.7,1.9); ax.set_yticks([0,1]); ax.set_yticklabels(["XXZ","TFIM"],fontsize=12)
ax.set_xlabel("$M_{AF}^2 = \\langle A^2 \\rangle / N^2$ (log scale)",fontsize=12)
ax.annotate("",xy=(M_X[0],0.55),xytext=(M_T[-1],0.55),arrowprops=dict(arrowstyle="<->",color=RED,lw=1.8)); ax.text(np.sqrt(M_X[0]*M_T[-1]),0.68,"no overlap",ha="center",fontsize=10,color=RED,fontweight="bold")
ax.text(0.0052,1.45,"0.0052",fontsize=9,ha="left"); ax.text(0.0435,1.45,"0.0435",fontsize=9,ha="left"); ax.text(0.1667,-0.5,"0.1667",fontsize=9,ha="left"); ax.text(0.7328,-0.5,"0.7328",fontsize=9,ha="right")
ax.legend(frameon=False,loc="lower center",bbox_to_anchor=(0.5,-0.42),ncol=2,fontsize=10.5); ax.set_title("Reference order parameter: the TFIM and XXZ ranges do not overlap",color=INK,fontweight="bold",fontsize=13)
save(fig,"Figure_06_Magnitude")

# F07 energies
fig,(a1,a2)=plt.subplots(1,2,figsize=(11.4,4.6),facecolor="white")
for a in (a1,a2):
    a.set_facecolor("white"); a.grid(color=GRID,lw=0.9); a.set_axisbelow(True)
    for s in ("top","right"): a.spines[s].set_visible(False)
a1.plot(H,E_T,"-o",c=BLU,lw=2.2,ms=8); a1.set_xlabel("transverse field h",fontsize=11.5); a1.set_ylabel("$E_0/N$",fontsize=12); a1.set_title("TFIM, N = 12",color=INK,fontweight="bold")
for h,e in zip(H,E_T): a1.annotate(f"{e:.4f}",(h,e),textcoords="offset points",xytext=(5,-14),fontsize=8.4)
a2.plot(D,E_X,"-D",c=ORG,lw=2.2,ms=7); a2.set_xlabel("anisotropy $\\Delta$",fontsize=11.5); a2.set_title("XXZ, N = 12",color=INK,fontweight="bold")
a2.axvspan(2.15,2.6,color=LRED,alpha=0.8,zorder=0); a2.text(2.38,-1.35,"held out",ha="center",fontsize=8.8,color=RED)
for d,e in zip(D[::2],E_X[::2]): a2.annotate(f"{e:.4f}",(d,e),textcoords="offset points",xytext=(4,-14),fontsize=8.4)
fig.suptitle("Ground-state energy per site from exact diagonalization (Lanczos)",color=INK,fontweight="bold",fontsize=13); fig.tight_layout()
save(fig,"Figure_07_Energies")

# F08 decision rule
fig,ax=canvas(12.2,6.6,12.2,6.6); title(ax,6.1,6.3,"Decision rule: Bonferroni-adjusted one-sided 99.6667% bounds")
box(ax,0.3,3.2,3.3,2.2,"Inputs per arm\n$R^2_\\varphi$ and $\\Delta R^2_m = R^2_\\varphi - R^2_m$\nm: random $\\varphi$, zz_raw,\nsymmetry_structure\npaired bootstrap, B = 5000",INK,LG,9.4,True)
box(ax,4.4,4.5,3.7,1.1,"$L_m = Q_{0.003333}(\\Delta R^2_{b,m})$\n$U_m = Q_{0.996667}(\\Delta R^2_{b,m})$",GRY,"white",9.6)
box(ax,4.4,2.9,3.7,1.1,"0.003333 = 0.01 / 3\n(three comparisons)",GRY,"white",9.4)
arr(ax,(3.6,4.4),(4.4,5.0),GRY); arr(ax,(3.6,4.0),(4.4,3.5),GRY)
rules=[("Positive","$R^2_\\varphi \\geq 0.50$ and $L_m > 0$\nfor all applicable m",TEAL,LTEAL),("Strong Negative (AND)","$U_m < 0$ for all\napplicable m",RED,LRED),("Strong Negative (ABS)","$Q_{0.996667}(R^2_\\varphi) < 0.25$\nindependent of baselines",RED,LRED)]
for i,(t,d,c,f) in enumerate(rules):
    y=4.6-i*1.5; box(ax,8.9,y,3.1,1.25,t+"\n"+d,c,f,9,True); arr(ax,(8.1,5.0 if i==0 else (4.7 if i==1 else 3.5)),(8.9,y+0.62),GRY)
ax.text(6.1,0.35,"symmetry_structure is NOT_APPLICABLE for the bootstrap (Protocol Amendment 001), so only random $\\varphi$ and zz_raw enter the AND rule.\nWith B = 5000 only about 17 resamples lie in the 0.333% tail, so U and L are coarse.",ha="center",fontsize=9.2,color=INK,style="italic")
save(fig,"Figure_08_DecisionRule")

# F09 VAE training (digitised)
c=json.load(open("vae_curve.json")); ep=np.arange(1,51)
fig,ax=axes(8.6,5.0,"both"); ax.plot(ep,c["train"],c=BLU,lw=2.4,label="training"); ax.plot(ep,c["val"],c=ORG,lw=2.4,ls="--",label="validation")
ax.set_xlabel("epoch",fontsize=12); ax.set_ylabel("reconstruction loss",fontsize=12); ax.legend(frameon=False,fontsize=11); ax.set_ylim(0.08,0.70)
ax.set_title("VAE training on TFIM snapshots (d = 8)\nvalues read from the original figure; approximate",color=INK,fontweight="bold",fontsize=12.5)
save(fig,"Figure_09_VAETraining")

# F10 R2 comparison
fig,ax=axes(9.2,5.5)
names=["$\\varphi$","random $\\varphi$","symmetry_structure","zz_raw"]; keys=["phi","random_phi","symmetry_structure","zz_raw"]; x=np.arange(4); w=0.36
p=[R2[k][0] for k in keys]; s=[R2[k][1] for k in keys]
b1=ax.bar(x-w/2,p,w,color=BLU,edgecolor="#222",lw=0.8,label="primary_raw",zorder=3); b2=ax.bar(x+w/2,s,w,color=ORG,edgecolor="#222",lw=0.8,label="sign_invariant",zorder=3)
for bars,vals in ((b1,p),(b2,s)):
    for r,v in zip(bars,vals): ax.text(r.get_x()+r.get_width()/2,v+(0.008 if v>=0 else -0.008),f"{v:+.3f}",ha="center",va="bottom" if v>=0 else "top",fontsize=10.5,fontweight="bold")
ax.axhline(0,c="#222",lw=1.4); ax.set_xticks(x); ax.set_xticklabels(names,fontsize=11.5); ax.set_ylabel("$R^2$ on XXZ",fontsize=12); ax.set_ylim(-0.27,0.28); ax.legend(frameon=False,fontsize=10.5,loc="upper left")
ax.set_title("Representation transfer: $R^2$ per model and arm",color=INK,fontweight="bold",fontsize=13.5)
save(fig,"Figure_10_R2")

# F11 bootstrap (digitised, normalised, correct axis)
h=json.load(open("hist.json")); fig,axs=plt.subplots(1,2,figsize=(12.4,5.0),facecolor="white")
spec=[("left","$\\varphi$ versus random $\\varphi$ (primary_raw)",-0.049,-0.038,0.0047,BLU),("right","$\\varphi$ versus zz_raw (primary_raw)",-0.302,-0.289,0.0060,TEAL)]
for a,(k,t,pt,U,bw,c) in zip(axs,spec):
    a.set_facecolor("white"); a.grid(axis="y",color=GRID,lw=0.9); a.set_axisbelow(True)
    for s_ in ("top","right"): a.spines[s_].set_visible(False)
    xs=np.array([q[0] for q in h[k]]); ys=np.array([q[1] for q in h[k]]); ys=ys/ys.sum()
    a.bar(xs,ys,width=bw*0.95,color=c,alpha=0.75,edgecolor="#222",lw=0.5,zorder=3)
    a.axvline(0,c=RED,ls="--",lw=2,label="$\\Delta R^2 = 0$",zorder=4); a.axvline(U,c="#1B7F3B",ls=":",lw=2.6,label=f"$U$ = {U:+.3f}",zorder=4)
    a.set_xlim(min(xs.min()-0.02,-0.15) if k=="left" else -0.45,0.04); a.set_xlabel("$\\Delta R^2$ ($\\varphi$ minus baseline)",fontsize=11.5); a.set_title(t,color=INK,fontweight="bold",fontsize=11.5); a.legend(frameon=False,fontsize=10,loc="upper left")
axs[0].set_ylabel("share of bootstrap resamples per bin",fontsize=11)
fig.suptitle("Bootstrap distributions of $\\Delta R^2$ (primary arm), redrawn with a true zero",color=INK,fontweight="bold",fontsize=13); fig.tight_layout()
save(fig,"Figure_11_Bootstrap")

# F12 delta R2 point estimates and U
fig,ax=plt.subplots(figsize=(9.6,5.2),facecolor="white"); ax.set_facecolor("white"); ax.grid(axis="x",color=GRID,lw=0.9); ax.set_axisbelow(True)
for s_ in ("top","right"): ax.spines[s_].set_visible(False)
rows=[("primary_raw: vs random $\\varphi$",-0.049,-0.038),("primary_raw: vs zz_raw",-0.302,-0.289),("sign_invariant: vs random $\\varphi$",0.026,0.037),("sign_invariant: vs zz_raw",-0.104,None)]
for i,(nm,pt,U) in enumerate(rows):
    y=len(rows)-1-i; c=TEAL if (U is not None and U<0) else (RED if U is not None else GRY)
    ax.scatter([pt],[y],s=110,c=c,zorder=3,edgecolor="white"); ax.text(pt,y+0.2,f"{pt:+.3f}",ha="center",fontsize=9.8,fontweight="bold")
    if U is not None: ax.plot([pt,U],[y,y],c=c,lw=3,zorder=2); ax.scatter([U],[y],s=150,marker="|",c=c,lw=3.5,zorder=4); ax.text(U,y-0.3,f"$U$ = {U:+.3f}",ha="center",fontsize=9.6,color=c)
    else: ax.text(pt,y-0.3,"$U$ not reported",ha="center",fontsize=9.4,color=GRY)
ax.axvline(0,c="#222",lw=1.6); ax.set_yticks(range(4)); ax.set_yticklabels([r[0] for r in rows][::-1],fontsize=10.8); ax.set_ylim(-0.7,3.6); ax.set_xlim(-0.36,0.1)
ax.set_xlabel("$\\Delta R^2$ = $R^2_\\varphi - R^2_m$  (dot: point estimate from Table 2; bar end: upper bound $U_m$)",fontsize=10.2)
ax.text(-0.355,3.35,"AND rule requires every $U_m < 0$ (left of the line)",fontsize=9.6,color=INK)
ax.set_title("Upper bounds on the advantage of $\\varphi$ over each baseline",color=INK,fontweight="bold",fontsize=13)
save(fig,"Figure_12_DeltaR2")

# F13 arms comparison
fig,axs=plt.subplots(1,2,figsize=(12.6,6.0),facecolor="white")
for a,(arm,idx,col,lab,badges) in zip(axs,[("primary_raw",0,BLU,"raw snapshots (int8, $\\pm 1$)",[("Strong Negative AND: true",TEAL),("Strong Negative ABS: true",TEAL)]),("sign_invariant",1,ORG,"snapshots multiplied by a per-configuration gauge sign\n(TFIM: sign of $\\sum_i Z_i$; XXZ: sign of $\\sum_i (-1)^i Z_i$)",[("Strong Negative AND: false",RED),("Strong Negative ABS: true",TEAL)])]):
    a.set_facecolor("white"); a.grid(axis="x",color=GRID,lw=0.9); a.set_axisbelow(True)
    for s_ in ("top","right"): a.spines[s_].set_visible(False)
    vals=[R2[k][idx] for k in keys]; cl=[BLU if idx==0 else ORG,GRY,TEAL,TEAL]
    a.barh(range(4),vals[::-1],color=cl[::-1],edgecolor="#222",lw=0.8,zorder=3)
    for i,v in enumerate(vals[::-1]): a.text(v+(0.008 if v>=0 else -0.008),i,f"{v:+.3f}",va="center",ha="left" if v>=0 else "right",fontsize=10.5,fontweight="bold")
    a.axvline(0,c="#222",lw=1.4); a.set_yticks(range(4)); a.set_yticklabels(names[::-1],fontsize=10.8); a.set_xlim(-0.3,0.3); a.set_xlabel("$R^2$",fontsize=11.5)
    a.set_title(arm+"\n"+lab,color=col if idx==0 else "#9A6000",fontweight="bold",fontsize=10.2,pad=8)
    for j,(b,c_) in enumerate(badges): a.add_patch(Rectangle((0.03+0.48*j,-0.32),0.44,0.07,transform=a.transAxes,fc=LTEAL if c_==TEAL else LRED,ec=c_,lw=1.5,clip_on=False)); 
    for j,(b,c_) in enumerate(badges): a.text(0.25+0.48*j,-0.285,b,transform=a.transAxes,ha="center",va="center",fontsize=7.2,fontweight="bold",color=c_)
fig.suptitle("Experimental arms: primary versus gauge-sign-normalised snapshots",color=INK,fontweight="bold",fontsize=13.5,y=1.04); fig.subplots_adjust(wspace=0.55,bottom=0.2,top=0.8)
save(fig,"Figure_13_Arms")

# F14 threshold gap
fig,ax=axes(9.2,5.3,"x")
arms=["primary_raw","sign_invariant"]; pt=[-0.203,-0.005]; q=[-0.196,0.006]
for i,(a_,p_,q_) in enumerate(zip(arms,pt,q)):
    y=1-i; ax.barh(y,p_,0.38,color=BLU if i==0 else ORG,edgecolor="#222",lw=0.8,zorder=3); ax.scatter([q_],[y],marker="D",s=90,c="white",edgecolor="#222",zorder=4,lw=1.6)
    ax.text(-0.29,y-0.33,f"$R^2_\\varphi$ = {p_:+.3f};  $Q_{{0.996667}}$ = {q_:+.3f}",fontsize=9.8)
ax.axvline(0.25,c=RED,ls="--",lw=2); ax.text(0.255,1.62,"0.25: Strong Negative (ABS)\nthreshold",color=RED,fontsize=9.4,va="top"); ax.axvline(0.50,c=TEAL,ls="--",lw=2); ax.text(0.505,1.62,"0.50: Positive\nthreshold",color=TEAL,fontsize=9.4,va="top")
ax.axvline(0,c="#222",lw=1.4); ax.set_yticks([0,1]); ax.set_yticklabels(["sign_invariant","primary_raw"],fontsize=11.5); ax.set_xlim(-0.3,0.62); ax.set_ylim(-0.7,1.75)
ax.set_xlabel("$R^2_\\varphi$ (bar) and 99.6667% quantile (diamond)",fontsize=11.5); ax.set_title("Distance of $\\varphi$ from the decision thresholds",color=INK,fontweight="bold",fontsize=13)
save(fig,"Figure_14_ThresholdGap")

# F15 gates
fig,ax=axes(9.0,4.6,"x")
G=[("A  Config and data",8,8),("B  Training",14,14),("C  Analysis",15,15),("D  Unit tests",5,5),("E  Integration",5,6)]
for i,(n,p,t) in enumerate(G):
    y=len(G)-1-i; ax.barh(y,t,0.5,color="#E6E9EF",edgecolor="#222",lw=0.8,zorder=2); ax.barh(y,p,0.5,color=TEAL if p==t else ORG,edgecolor="#222",lw=0.8,zorder=3); ax.text(t+0.3,y,f"{p}/{t}"+("   E02 blocked: minimum_sst unresolved" if p<t else ""),va="center",fontsize=10.4,fontweight="bold")
ax.set_yticks(range(5)); ax.set_yticklabels([g[0] for g in G][::-1],fontsize=11); ax.set_xlim(0,27); ax.set_xlabel("checks passed (teal or orange) of checks defined (grey)",fontsize=11)
ax.set_title("Gate status: 47 of 48 checks pass (198 pytest tests, 1 skipped, 0 failed)",color=INK,fontweight="bold",fontsize=12.5)
save(fig,"Figure_15_Gates")

# F16 hypotheses
fig,ax=canvas(12.4,6.4,12.4,6.4); title(ax,6.2,6.1,"Two non-exclusive hypotheses for the failure of $\\varphi$")
box(ax,0.3,0.6,5.8,4.9,"",BLU,"#F6F9FE",lw=2); box(ax,6.4,0.6,5.7,4.9,"",ORG,"#FFFAF1",lw=2)
ax.text(3.2,5.15,"(a) Magnitude extrapolation",ha="center",fontsize=11.2,fontweight="bold",color=BLU); ax.text(9.25,5.15,"(b) Pattern mismatch",ha="center",fontsize=11.2,fontweight="bold",color="#9A6000")
ax.plot([0.9,5.6],[3.4,3.4],c="#222",lw=1.4)
def pos(v): return 0.9+v/0.75*4.7
ax.add_patch(Rectangle((pos(0.0052),3.55),pos(0.0435)-pos(0.0052),0.5,fc=BLU,alpha=0.8)); ax.text(pos(0.0235),4.2,"TFIM\n0.005 to 0.044",ha="center",fontsize=9,color=BLU,fontweight="bold")
ax.add_patch(Rectangle((pos(0.1667),2.7),pos(0.7328)-pos(0.1667),0.5,fc=ORG,alpha=0.85)); ax.text(pos(0.45),2.2,"XXZ  0.167 to 0.733",ha="center",fontsize=9,color="#9A6000",fontweight="bold")
for v in (0,0.25,0.5,0.75): ax.plot([pos(v)]*2,[3.34,3.46],c="#222",lw=1.2); ax.text(pos(v),3.12,f"{v:g}",ha="center",fontsize=8)
ax.text(3.2,1.3,"the probe sees targets only in the TFIM-like\ntail of the range during encoder training;\nXXZ values lie entirely outside it",ha="center",fontsize=9.4,color=INK)
def chain(x0,y,pat,c):
    for i,s in enumerate(pat):
        x=x0+i*0.43; ax.add_patch(FancyArrow(x,y-0.28*s,0,0.56*s,width=0.06,head_width=0.2,head_length=0.17,length_includes_head=True,fc=c,ec=c))
chain(6.9,4.35,[1,1,1,-1,1,1,1,1,-1,1,1,1],BLU); ax.text(6.7,4.75,"TFIM: uniform $Z_2$ breaking",fontsize=9.2,color=BLU,fontweight="bold",ha="left")
chain(6.9,2.85,[1,-1,1,-1,1,-1,1,-1,1,-1,1,-1],"#9A6000"); ax.text(6.7,3.3,"XXZ, $\\Delta > 1$: staggered pattern",fontsize=9.2,color="#9A6000",fontweight="bold",ha="left")
ax.text(9.25,1.3,"a representation tuned to uniform patterns\nneed not expose the staggered amplitude\nthat defines $M_{AF}^2$",ha="center",fontsize=9.4,color=INK)
ax.text(6.2,0.2,"These cartoons illustrate the hypotheses; EXP-01 does not separate them.",ha="center",fontsize=9.6,color=GRY,style="italic")
save(fig,"Figure_16_Hypotheses")

# F17 LOO floor
fig,ax=axes(9.4,5.4)
vals=[("$\\varphi$ (primary)",-0.203,BLU),("random $\\varphi$ (primary)",-0.154,GRY),("$\\varphi$ (sign inv.)",-0.005,ORG),("random $\\varphi$ (sign inv.)",-0.031,GRY),("zz_raw (both)",0.099,TEAL),("symmetry (primary)",0.041,TEAL),("symmetry (sign inv.)",0.220,TEAL)]
for i,(n,v,c) in enumerate(vals): ax.bar(i,v,0.6,color=c,edgecolor="#222",lw=0.8,zorder=3); ax.text(i,v+(0.01 if v>=0 else -0.01),f"{v:+.3f}",ha="center",va="bottom" if v>=0 else "top",fontsize=10,fontweight="bold")
fl=1-(9/8)**2; ax.axhline(fl,c=RED,ls="--",lw=2); ax.text(6.4,fl-0.012,f"constant-mean predictor, if $R^2$ is pooled over 9 LOO folds: {fl:+.3f}",ha="right",va="top",fontsize=9.4,color=RED)
ax.axhline(0,c="#222",lw=1.3); ax.set_xticks(range(len(vals))); ax.set_xticklabels([v[0] for v in vals],rotation=22,ha="right",fontsize=9.8); ax.set_ylabel("$R^2$",fontsize=12); ax.set_ylim(-0.33,0.28)
ax.set_title("Reading negative $R^2$: reference level for a constant predictor",color=INK,fontweight="bold",fontsize=12.8)
save(fig,"Figure_17_LOOFloor")

# F18 roadmap
fig,ax=canvas(12.4,5.6,12.4,5.6); title(ax,6.2,5.3,"Outlook: EXP-01 and the directions it motivates")
st=[("EXP-01","TFIM to XXZ\nN = 12\ncompleted",TEAL,LTEAL),("larger sizes","N = 16 sparse ED\nN = 20 DMRG\n(deferred)",BLU,LBLU),("more encoders","several d and seeds\nother objectives",BLU,LBLU),("other transfers","further family pairs\nand observables",INK,LG),("attribution","which factor drives\ntransfer or failure",INK,LG)]
for i,(t,d,c,f) in enumerate(st):
    x=0.2+i*2.45; ax.add_patch(Polygon([[x,1.6],[x+2.0,1.6],[x+2.3,2.85],[x+2.0,4.1],[x,4.1],[x+0.3,2.85]],fc=f,ec=c,lw=2.0,ls="-" if i==0 else "--"))
    ax.text(x+1.15,3.65,t,ha="center",fontsize=11,fontweight="bold",color=c); ax.text(x+1.15,2.6,d,ha="center",va="center",fontsize=9,linespacing=1.4)
ax.text(6.2,0.8,"Directions follow from the stated limitations and are anticipated, not committed.",ha="center",fontsize=10,color=GRY,style="italic")
save(fig,"Figure_18_Outlook")
print("figures ok")
