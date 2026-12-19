import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from matplotlib.patches import Rectangle, FancyArrow
fig=plt.figure(figsize=(8.27,11.69));fig.patch.set_facecolor("#FBF4EA")
ax=fig.add_axes([0,0,1,1]);ax.set_xlim(0,8.27);ax.set_ylim(0,11.69);ax.axis("off")
rng=np.random.default_rng(25371981)
def band(y):
    for i,x in enumerate(np.arange(0.5,7.8,0.26)):
        s=1 if (i%2==0) else -1
        if rng.random()<0.12: s=-s
        c="#E3C9A8" if s>0 else "#C5D9DC"
        ax.add_patch(FancyArrow(x,y-0.12*s,0,0.24*s,width=0.025,head_width=0.09,head_length=0.07,length_includes_head=True,fc=c,ec=c))
band(11.12);band(0.55)
for x in np.arange(0.8,7.6,0.55):
    for y in np.arange(1.2,10.6,0.55): ax.plot(x,y,".",c="#EFE3D3",ms=1.6)
ax.add_patch(Rectangle((0.3,0.3),7.67,11.09,fc="none",ec="#B5603A",lw=0.9))
ax.add_patch(Rectangle((0.34,0.34),7.59,11.01,fc="none",ec="#5C9AA3",lw=0.4))
fig.savefig("bg.png",dpi=110)
