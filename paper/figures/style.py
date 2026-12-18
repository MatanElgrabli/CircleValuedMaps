"""Real phase in the original Figure 1 blues, with the web paper's map arrows."""
import numpy as np
import matplotlib as mpl
mpl.use("pdf")
from matplotlib import pyplot as plt, patheffects as pe
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.patches import Polygon

mpl.rcParams.update({"pdf.fonttype":42, "mathtext.fontset":"cm",
                     "font.family":"STIXGeneral","font.size":9.5,
                     "axes.linewidth":.55, "axes.edgecolor":"#57524a",
                     "xtick.color":"#413e37","ytick.color":"#413e37",
                     "savefig.dpi":450,"text.color":"#17150f"})
INK, CUT, PAPER, BLUE = "#17150f","#8c1c2b","#fffdf7","#1c3f7c"
COLORS = ["#17314f","#335a82","#2a476b","#446181"]
def phase_rgb(angle,low=None,high=None):
    """Normalize a real branch on each panel. A larger phase is darker."""
    t=np.asarray(angle)
    low=t.min() if low is None else low
    high=t.max() if high is None else high
    f=((t-low)/(high-low)).clip(0,1)[...,None]
    return (np.array([232.,241.,251.])-f*np.array([127.,111.,89.]))/255

def field_arrows(ax,x,y,angle,length):
    """Fine, centred map values. Length is the full arrow length in plot units."""
    q=np.column_stack((x,y))
    d=np.column_stack((np.cos(angle),np.sin(angle)))*np.asarray(length).reshape(-1,1)
    normal=np.column_stack((-d[:,1],d[:,0]))
    start, tip=q-.5*d,q+.5*d
    ax.add_collection(LineCollection(np.stack([start,q+.32*d],axis=1),
                      lw=.51,color=INK,capstyle="round",zorder=2))
    ax.add_collection(PolyCollection(np.stack([tip,q+.143*d+.196*normal,q+.143*d-.196*normal],axis=1),
                      facecolor=INK,edgecolor="none",zorder=2))

def sheet(w,h):
    return plt.figure(figsize=(w/72,h/72))

def chart(fig,x,y,w,h,bounds):
    pw,ph=fig.get_size_inches()*72
    ax=fig.add_axes((x/pw,y/ph,w/pw,h/ph))
    x0,y0,x1,y1=bounds
    ax.set(xlim=(x0,x1),ylim=(y0,y1),aspect="equal")
    ax.tick_params(length=0,pad=4)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.pt=(x1-x0)/w
    return ax

def caption(fig,x,y,text,size=10):
    w,h=fig.get_size_inches()*72
    fig.text(x/w,y/h,text,ha="center",va="center",size=size)

def tag(ax,pt,text,offset=(5,6),size=9.5,ha="left",color=INK):
    ax.annotate(text,pt,xytext=offset,textcoords='offset points',ha=ha,va="center",
                color=color,fontsize=size,zorder=9,
                path_effects=[pe.withStroke(linewidth=2.4,foreground=PAPER)])

def vortex(ax,p,sign):
    ax.plot(*p,"o",markersize=5.65,mfc=INK if sign>0 else PAPER,mec=INK,
            mew=1.05,zorder=7,clip_on=False,
            path_effects=[pe.withStroke(linewidth=2.05,foreground=PAPER)])

def cut(ax,a,b,color=CUT,dashed=False,weight=1.65,heads=(.5,)):
    a,b=np.array(a),np.array(b)
    d=b-a
    L=np.linalg.norm(d)
    u=d/L
    n=np.array([-u[1],u[0]])
    ax.plot(*np.stack([a,b]).T,color=color,linewidth=weight,zorder=4,
            linestyle=(0,(3,2.5)) if dashed else '-',solid_capstyle='butt',
            path_effects=[pe.withStroke(linewidth=weight+1.06,foreground=PAPER,alpha=.69)])
    if not dashed and L>ax.pt*12:
        for f in heads:
            c=a+f*d
            r=ax.pt*min(2.65,.116*L/ax.pt)
            ax.add_patch(Polygon([c+r*u,c-r*u+r*n,c-r*u-r*n],
                         facecolor=color,edgecolor=color,lw=.25,zorder=5))
