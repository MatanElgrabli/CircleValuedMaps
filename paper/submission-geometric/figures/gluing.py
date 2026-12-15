"""Figures 2 and 3. Run python gluing.py with NumPy and Matplotlib installed."""
from pathlib import Path
import numpy as np
from numpy import pi
from style import (plt, chart, sheet, caption, INK, BLUE, CUT, PAPER, tag,
                   vortex, field_arrows, cut, phase_rgb)
from matplotlib.patches import Circle

OUT=Path(__file__).resolve().parent

def coordinates(x,y,A,B):
    dx,dy=np.subtract(B,A)
    scale=dx*dx+dy*dy
    t=((x-A[0])*dx+(y-A[1])*dy)/scale
    n=((y-A[1])*dx-(x-A[0])*dy)/scale
    return t,n

def dipole(x,y,A,B,eps):
    # The real phase is 0 outside. It increases by 2 pi when one crosses
    # the directed segment from its right to its left.
    t,n=coordinates(x,y,A,B)
    h=eps*np.minimum(t,1-t)
    value=pi*(np.where(n>=0,1.,-1.)-n/np.maximum(h,1.e-14))
    return np.where(abs(n)<h,value,0.)

def phase(x,y,path,eps):
    return sum(dipole(x,y,a,b,eps) for a,b in zip(path,path[1:]))

def field(ax,path,eps):
    x0,x1=ax.get_xlim()
    y0,y1=ax.get_ylim()
    n=int((x1-x0)/ax.pt*6)
    m=int((y1-y0)/ax.pt*6)
    x=x0+(np.arange(n)[None,:]+.5)*(x1-x0)/n
    y=y0+(np.arange(m)[:,None]+.5)*(y1-y0)/m
    angle=phase(x,y,path,eps)
    ax.imshow(phase_rgb(angle,-pi,pi),origin="lower",extent=(x0,x1,y0,y1),interpolation="none")

def outline(ax,a,b,e):
    d=np.subtract(b,a)
    c=a+.5*d
    n=.5*e*np.array([-d[1],d[0]])
    shape=np.array([a,c+n,b,c-n,a])
    ax.plot(*shape.T,lw=.52,dashes=(2.4,2),color=BLUE,alpha=.87)

def save(fig,name):
    fig.savefig(OUT/(name+".pdf"),metadata={"Title":name.title()})
    plt.close(fig)

def elementary():
    fig=sheet(302,144)
    ax=chart(fig,17,16,282,126,(-1.175,-.525,1.175,.525))
    A,B=(-1,0),(1,0)
    e=.42
    field(ax,[A,B],e)
    outline(ax,A,B,e)
    # Midpoint sampling inside the lens resolves the full turn near its tips.
    for x in np.arange(-12,13)/13:
        half=e*(1-abs(x))
        m=max(1,round(half/.081))
        yy=(np.arange(-m,m)+.5)*half/m
        xx=np.full_like(yy,x)
        field_arrows(ax,xx,yy,dipole(xx,yy,A,B,e),min(.058,.75*half/m))
    x,y=np.meshgrid(np.arange(-14,15)/12.55,(np.arange(-6,6)+.5)*.087)
    keep=(abs(y)>e*(1-abs(x))+.032)&(np.hypot(abs(x)-1,y)>.067)
    field_arrows(ax,x[keep],y[keep],np.zeros(keep.sum()),.054)
    cut(ax,A,B,heads=(.26,.74),weight=1.38)
    for x,s,name in [(-1,-1,"$N$"),(1,1,"$P$")]:
        vortex(ax,(x,0),s)
        tag(ax,(x,0),name,(-6 if x<0 else 6,8),ha='center')
    ax.set_xticks([-1,0,1],[r"$-1$",r"$0$",r"$1$"])
    ax.set_yticks([-e,0,e],[r"$-\varepsilon$",r"$0$",r"$\varepsilon$"])
    save(fig,"elementary-dipole")

def product():
    fig=sheet(400,131)
    path=np.array([(10,30),(49,68),(101,68),(140,30)],float)
    e=.60
    for i,(x,width,title) in enumerate([(1,119,"Subdivision"),(130,150,"Product"),(289,110,"Closed chain")]):
        ax=chart(fig,x,3,width,106,(0,0,width,106))
        caption(fig,x+width/2,120,title,10.4)
        if i==0:
            a=path.copy()
            a[:,0]=9+(a[:,0]-10)*101/130
            ax.set_facecolor("#edf3fa")
            t=np.linspace(0,1,201)
            ax.plot(9+101*t,30+38*np.sin(t*pi)/np.sin(.3*pi),color=BLUE,lw=1.15)
            for j,(p,q) in enumerate(zip(a,a[1:])):
                cut(ax,p,q,weight=1.35)
                tag(ax,(p+q)/2,r"$\lambda_"+str(j+1)+"$",((1-j)*5,-10),ha='center')
            for j,s in enumerate(["$N$","$a$","$b$","$P$"]):
                tag(ax,a[j],s,(0,10),ha='center')
                if j in [1,2]:
                    ax.plot(*a[j],"o",mfc=INK,mec=INK,ms=3.4,zorder=8)
            vortex(ax,a[0],-1)
            vortex(ax,a[-1],1)
            continue
        if i==1:
            a=path
        else:
            angles=np.arange(7)*pi/3
            a=np.column_stack([55+40*np.cos(angles),53+40*np.sin(angles)])
            a[-1]=a[0]
        field(ax,a,e)
        # Intersecting lozenges contribute additively to the phase.
        X,Y=np.meshgrid(np.arange(5,width,9),np.arange(5,106,9))
        keep=(X<width-2.8)&(Y<103)
        if i==2:
            keep&=np.hypot(X-55,Y-53)>20
            ax.add_patch(Circle((55,53),16,fc='white',ec=BLUE,lw=.55))
        for p,q in zip(a,a[1:]):
            outline(ax,p,q,e)
            t,n=coordinates(X,Y,p,q)
            keep&=(abs(n)*np.linalg.norm(q-p)>3.9)|(t<-.04)|(t>1.04)
            cut(ax,p,q,weight=1.3)
        if i==1:
            for j,s in enumerate(["$N$","$a$","$b$","$P$"]):
                xx,yy=a[j]
                off=-10 if j==0 or j==3 else 10
                keep&=(np.hypot(X-xx,Y-yy-off)>7)&(np.hypot(X-xx,Y-yy)>5)
                tag(ax,a[j],s,(0,off),ha='center')
            vortex(ax,a[0],-1)
            vortex(ax,a[-1],1)
        field_arrows(ax,X[keep],Y[keep],phase(X[keep],Y[keep],a,e),5.95)
        # Test local degrees, including every cancellation in the product.
        for j,point in enumerate(a):
            t=np.linspace(.002,2*pi+.002,1201)
            theta=phase(point[0]+.15*np.cos(t),point[1]+.15*np.sin(t),a,e)
            degree=np.diff(np.unwrap(theta)).sum()/(2*pi)
            expected=(int(j==len(a)-1)-int(j==0)) if i==1 else 0
            assert np.isclose(degree,expected)
    save(fig,"gluing")

if __name__=="__main__":
    elementary()
    product()
