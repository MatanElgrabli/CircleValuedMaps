"""Two coarea diagrams. Run python levels.py with NumPy and Matplotlib."""
from pathlib import Path
import numpy as np
from numpy import pi, sin, cos
from matplotlib.patches import Circle, Polygon
from style import (sheet,chart,caption,field_arrows,cut,tag,vortex,phase_rgb,
                   plt,INK,CUT,BLUE,PAPER,pe)
OUT=Path(__file__).resolve().parent
alpha=-pi/2
longitudes=(alpha+2*pi*np.arange(3))/3
light="#7e99b7"
stroke=[pe.withStroke(linewidth=2.56,foreground=PAPER,alpha=.78)]

def north_south(fig,center,sign):
    # Oriented pole charts (X,-Y) at the south pole and (X,Y) at the north.
    ax=chart(fig,center-49,22,98,98,(-1,-1,1,1))
    ax.set_axis_off()
    v=np.linspace(-1,1,720)
    theta=np.arctan2(v[:,None],v[None,:])
    phi=np.mod(sign*3*theta-alpha,2*pi)
    disk=Circle((0,0),.994,fc="none",ec=BLUE,lw=.55,zorder=3)
    ax.add_patch(disk)
    img=ax.imshow(phase_rgb(phi,0,2*pi),origin="lower",
                  extent=(-1,1,-1,1),interpolation="none")
    img.set_clip_path(disk)
    # Polar sampling keeps the central charge and all three rays clear.
    for n,r in [(9,.31),(15,.564),(21,.837)]:
        angle=sign*(alpha/3+2*pi*(np.arange(n)+.5)/n)
        field_arrows(ax,r*cos(angle),r*sin(angle),3*sign*angle,.155)
    for a in longitudes*sign:
        end=(.993*cos(a),.993*sin(a))
        start=(0,0)
        if sign>0:
            start,end=end,start
        cut(ax,start,end,weight=1.45,heads=(.49,))
    vortex(ax,(0,0),sign)
    # The standard profile in the oriented coordinate z, as in Section 2.
    caption(fig,center,9,r"$(z/|z|)^{-3}$" if sign<0 else r"$(z/|z|)^{3}$",11)

def sphere(fig):
    ax=chart(fig,137,8,126,126,(-1.02,-1.02,1.02,1.02))
    ax.set_axis_off()
    grid=np.linspace(-1.02,1.02,1024)
    x,z=grid[None,:],grid[:,None]
    y=-np.sqrt(np.maximum(0.,1-x*x-z*z))
    # Orthographic projection, looking from the negative Y axis.
    phi=(3*np.arctan2(y,x)-alpha)%(2*pi)
    lambert=np.maximum(0.,-.38*x-.76*y+.525*z)
    face=phase_rgb(phi,0,2*pi)*(.74+.26*lambert[:,:,None])
    ball=Circle((0,0),1,ec="#536781",lw=.65,fc="none",zorder=3)
    ax.add_patch(ball)
    img=ax.imshow(face,extent=(-1.02,1.02,-1.02,1.02),
                  origin="lower",interpolation="none")
    img.set_clip_path(ball)
    # Faint coordinate lines are guides. Only the red meridians form this level.
    polar=np.linspace(pi,0,501)
    for longitude in np.arange(-165,0,15)*pi/180:
        ax.plot(sin(polar)*cos(longitude),cos(polar),lw=.42,
                color="#f3f8ff",alpha=.46,zorder=1)
    for height in [-.75,-.4,0,.4,.75]:
        radius=np.sqrt(1-height**2)
        ax.plot([-radius,radius],[height]*2,lw=.42,color="#f3f8ff",alpha=.55)
    for longitude in longitudes:
        assert np.isclose(np.exp(3j*longitude),np.exp(1j*alpha))
        visible=sin(longitude)<0
        u=sin(polar)*cos(longitude)
        v=cos(polar)
        assert abs(np.hypot(np.hypot(np.diff(u),np.diff(sin(polar)*sin(longitude))),
                            np.diff(v)).sum()-pi)<1e-5
        ax.plot(u,v,color=CUT,lw=1.55 if visible else 1.13,zorder=4,
                ls="solid" if visible else (0,(3,2.3)),path_effects=stroke)
        for t in ([pi*.355,pi*.645] if visible else [pi*.5]):
            c=np.array([sin(t)*cos(longitude),cos(t)])
            tangent=np.array([-cos(t)*cos(longitude),sin(t)])
            d=2.9*ax.pt*tangent/np.linalg.norm(tangent)
            normal=np.array([-d[1],d[0]])
            tri=[c+d,c-d+.92*normal,c-d-.92*normal]
            ax.add_patch(Polygon(tri,fc=CUT,ec=CUT,lw=.2,zorder=5))
    for s in [-1,1]:
        vortex(ax,(0,s),s)
        tag(ax,(0,s),"$+3$" if s==1 else "$-3$",(7,s*1),size=9.7)

def meridians():
    fig=sheet(400,142)
    north_south(fig,56,-1)
    sphere(fig)
    north_south(fig,344,1)
    fig.savefig(OUT/"levels.pdf",metadata={"Title":"Three arcs in one regular level"})
    plt.close(fig)

def thin():
    # The full two-leg length of v_eps^{-1}(exp(i alpha)) is
    # 2 sqrt(1+eps^2(1-alpha/pi)^2). At alpha=pi both legs are horizontal.
    fig=sheet(400,102)
    for i,e in enumerate([.6,.24,.06]):
        x=[2,138,274][i]
        ax=chart(fig,x,2,124,82,(-1.104,-.73,1.104,.73))
        ax.set_axis_off()
        caption(fig,x+62,93,r"$\varepsilon="+str(e)+"$",10)
        vertices=[(-1,0),(0,e),(1,0),(0,-e)]
        ax.add_patch(Polygon(vertices,fc="#dae6f4",ec=BLUE,lw=.62,ls=(0,(2.4,2))))
        for t in np.linspace(-.8,.8,9):
            angle=pi*(1-t)
            assert np.isclose(e*t,e*(1-angle/pi))
            ax.plot([-1,0,1],[0,e*t,0],lw=.62,color=BLUE,alpha=.78)
        t=.6
        ax.plot([-1,0,1],[0,e*t,0],color=CUT,lw=1.38,zorder=3)
        for l,r in [((-1,0),(0,e*t)),((0,e*t),(1,0))]:
            cut(ax,l,r,weight=1.25)
        vortex(ax,(-1,0),-1)
        vortex(ax,(1,0),1)
        for s,name in [(-1,"$N$"),(1,"$P$")]:
            tag(ax,(s,0),name,(0,-10),size=9,ha='center')
    fig.savefig(OUT/"thin.pdf",metadata={"Title":"Level sets of thinning dipoles"})
    plt.close(fig)

if __name__=="__main__":
    meridians()
    thin()
