"""Render two cuts in a common orthographic torus view. Run with Python,
Matplotlib and NumPy. The torus illustrates the identifications only.
Lengths in the paper use the flat metric on the parameter square.
"""
from pathlib import Path
import numpy as np
from numpy import pi
from style import sheet, chart, vortex, CUT, PAPER, phase_rgb, plt
from matplotlib.patches import Polygon
from matplotlib import patheffects as pe

R, r = 2.15, .81
elevation = np.deg2rad(37)
s, c = np.sin(elevation), np.cos(elevation)
width = 181
height = 135
xmax = R+r+.065
ymax = xmax*height/width


def projected(x,y):
    """Input torus coordinates in units of pi. The outer equator is y=1."""
    u,v = pi*(x-1),pi*(y-1)
    rad = R+r*np.cos(v)
    front,z = rad*np.cos(u),r*np.sin(v)
    return rad*np.sin(u), -s*front+c*z, c*front+s*z


def depth(X,Y,tolerance=1.e-6):
    """First intersection with the tube, tracing along orthographic rays.
    The Euclidean distance to the solid gives a safe step on each ray.
    """
    x,y = X.ravel(),Y.ravel()
    depth = np.full_like(x,R+r)
    hit = np.zeros(x.shape, bool)
    i = np.arange(x.size)
    for _ in range(300):
        if not i.size:
            break
        d = depth[i]
        h,z = c*d-s*y[i], c*y[i]+s*d
        step = np.hypot(np.hypot(x[i],h)-R,z)-r
        depth[i] -= step
        hit[i[step<tolerance]] = True
        i = i[(step>=tolerance)&(depth[i]>=-R-r)]
    depth[~hit] = -np.inf
    return depth.reshape(X.shape)


def surface():
    n = 1460
    m = round(n*ymax/xmax)
    x,y = np.meshgrid(xmax*((np.arange(n)+.5)*2/n-1),
                      ymax*((np.arange(m)+.5)*2/m-1))
    d = depth(x,y,2.e-5)
    mask = np.isfinite(d)
    x,y,d = x[mask],y[mask],d[mask]
    h,z = c*d-s*y,c*y+s*d
    rad = np.hypot(x,h)
    # Unit normal of the tube, transformed back to screen coordinates.
    radial = (rad-R)/r
    nx,nh,nz = radial*x/rad, radial*h/rad, z/r
    ny,nd = c*nz-s*nh,c*nh+s*nz
    # Soft key and sky light, with occlusion on the inner wall.
    light = -.39*nx+.72*ny+.574*nd
    sky = (nz+1)/2
    inside = (.5-.5*radial)**2
    shade = .84-.48*(.5+.5*light)-.30*sky+.33*inside+.08*(1-nd)**3
    rgb = phase_rgb(shade,0,1)
    # Keep the fine light-blue rim visible against a white background.
    rgb *= (1-.21*(1-nd)**5-.12*inside)[:,None]
    image = np.zeros((m,n,4),np.uint8)
    image[mask,:3] = (255*rgb.clip(0,1)+.5).astype(np.uint8)
    image[mask,3] = 255
    return image


def oriented_path(ax,x,y,heads):
    X,Y,D = projected(x,y)
    coords = np.stack((X,Y),axis=1)
    first = depth(X,Y,1.e-8)
    visible = D >= first-.002
    if np.allclose(coords[0],coords[-1]):
        # Start a loop exactly at a change of visibility. No joins of
        # stroked paths should be visible in the middle of a solid arc.
        seam = np.flatnonzero(np.diff(visible))[0]+1
        arc = np.r_[seam:len(X)-1,0:seam+1]
        X,Y,visible = X[arc],Y[arc],visible[arc]
        heads = [(f-seam/(len(x)-1))%1 for f in heads]
        coords = coords[arc]
    breaks = np.r_[0,np.flatnonzero(np.diff(visible))+1,X.size]
    for show in (False,True):
        for i,j in zip(breaks[:-1],breaks[1:]):
            if visible[i]!=show or j-i<2:
                continue
            weight = 1.85 if show else 1.28
            ax.plot(X[i:j+1],Y[i:j+1],color=CUT,lw=weight,
                    linestyle="-" if show else (0,(2.5,2.3)),
                    solid_capstyle="round",dash_capstyle="round",zorder=4 if show else 2,
                    path_effects=[pe.withStroke(linewidth=weight+1.1,foreground=PAPER,alpha=.85)])
    for f in heads:
        i = round(f*(len(x)-1))
        assert visible[i]
        v = coords[i+1]-coords[i-1]
        v *= 2.65*ax.pt/np.linalg.norm(v)
        n = np.array([-v[1],v[0]])
        p = coords[i]
        ax.add_patch(Polygon([p+v,p-v+n,p-v-n],facecolor=CUT,edgecolor=CUT,lw=.25,zorder=5))
    return visible


def render():
    fig = sheet(398,height)
    image = surface()
    t = np.linspace(0,1,4001)
    for i in range(2):
        ax = chart(fig,103+201*i-width/2,0,width,height,(-xmax,-ymax,xmax,ymax))
        ax.set_axis_off()
        ax.imshow(image,extent=(-xmax,xmax,-ymax,ymax),interpolation="none",origin="lower")
        if i==0:
            visible = oriented_path(ax,.75+.5*t,1+2*t,[.18,.951])
            assert not visible.all()
        else:
            visible = oriented_path(ax,.75+.5*t,1+0*t,[.5])
            assert visible.all()
            loop = oriented_path(ax,1/3+0*t,2*t,[.75])
            assert not loop.all()
        assert visible[0] and visible[-1]
        for x,sign in [(.75,-1),(1.25,1)]:
            vortex(ax,projected(x,1)[:2],sign)
    fig.savefig(Path(__file__).with_suffix(".pdf"),metadata={"Title":"Two connections on a torus"})
    plt.close(fig)


if __name__=="__main__":
    render()
