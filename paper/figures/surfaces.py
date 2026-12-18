"""Generate Figures 1, 4 and 6. Coordinates in units of pi on a square torus."""
from pathlib import Path
import numpy as np
from numpy import pi
from style import (plt, INK, BLUE, CUT, PAPER, COLORS, sheet, chart, caption,
                   field_arrows, phase_rgb, tag, vortex, cut)
OUT=Path(__file__).resolve().parent
PAIR=[(.75,1,-1),(1.25,1,1)]
RECT=[(.6,.5,-1),(1.4,1.5,-1),(.6,1.5,1),(1.4,.5,1)]
DOUBLE=[(0,0,2),(1,1,2),(0,1,-2),(1,0,-2)]

def torus(zeroes):
    """The six-term Jacobi expansion from web/torus.js, with edge degrees (1,0)."""
    def phase(x,y):
        angle=pi*(x-.5*y*sum(t*d for t,_,d in zeroes))
        for X,Y,degree in zeroes:
            # Separate the two real coordinates to evaluate the grid efficiently.
            v=0j
            for k in range(6):
                a=(2*k+1)*pi*(x-X)*.5
                b=(2*k+1)*pi*(y-Y)*.5
                v=v+((-1)**k*np.exp(-pi*(k+.5)**2))*(
                    np.sin(a)*np.cosh(b)+1j*np.cos(a)*np.sinh(b))
            angle=angle+degree*np.angle(v)
        return angle
    return phase

def winding(x,y):
    return 2*pi*x+np.zeros_like(y)

def double(x,y):
    return 2*np.arctan2(np.sin(pi*y),np.sin(pi*x))

def verify(phase,vortices,origin,degrees):
    t=origin+np.linspace(0,2,1201)
    for p,q,d in [(phase(t,origin),phase(t,origin+2),degrees[0]),
                  (phase(origin,t),phase(origin+2,t),degrees[1])]:
        assert np.max(abs(np.exp(1j*p)-np.exp(1j*q)))<1e-10
        assert abs(np.diff(np.unwrap(p)).sum()/(2*pi)-d)<1e-8
    for x,y,d in vortices:
        angles=phase(x+.02*np.cos(pi*t),y+.02*np.sin(pi*t))
        assert np.isclose(np.diff(np.unwrap(angles)).sum()/(2*pi),d)

def frame(ax,o):
    labels=[r"$0$",r"$\pi$",r"$2\pi$"] if o==0 else [r"$-\pi/2$",r"$\pi/2$",r"$3\pi/2$"]
    ax.set_xticks(o+np.arange(3),labels)
    ax.set_yticks(o+np.arange(3),labels)
    ax.tick_params(pad=4.8,labelsize=8.6)
    for y in [o,o+2]:
        for edge in [1,0]:
            for shift in ([0] if edge else [-1.6,1.6]):
                c=o+1+shift*ax.pt
                v=c+np.array([-1.6,1.15,-1.6])*ax.pt
                w=y+np.array([-1.92,0,1.92])*ax.pt
                ax.plot(*( (v,w) if edge else (w,v) ),color=INK,lw=.75,clip_on=False,zorder=8)

def branch(angle,z,pieces):
    """Discrete line integrals with an extra 2 pi per right-to-left crossing.

    Check every horizontal and vertical step, including torus seams, as in
    web/torus.js. Vortex centres lie at grid vertices.
    """
    signs=np.zeros((2,len(z),len(z)),dtype=np.int8)
    for p,q in pieces:
        for k in (0,1):
            a,b=p[1-k],q[1-k]
            if a==b:
                continue
            i=np.flatnonzero((z>=min(a,b)) & (z<max(a,b)))
            pos=p[k]+(z[i]-a)*(q[k]-p[k])/(b-a)
            j=np.searchsorted(z,pos)-1
            (signs[k] if k==0 else signs[k].T)[i,j]+=int(np.sign(b-a))*(2*k-1)
    def step(k):
        delta=np.roll(angle,-1,axis=1-k)-angle
        return delta-2*pi*np.round(delta/(2*pi))+2*pi*signs[k]
    dx,dy=step(0),step(1)
    u=np.zeros_like(angle)
    u[1:,0]=dy[:-1,0].cumsum()
    u[:,1:]=u[:,:1]+dx[:,:-1].cumsum(axis=1)
    assert np.max(abs(np.roll(u,-1,axis=0)-u-dy))<1e-8
    assert np.max(abs(np.roll(u,-1,axis=1)-u-dx))<1e-8
    return u+angle[0,0]

def square(fig,x,y,side,phase,V,pieces,origin=0,keepout=()):
    o=origin
    ax=chart(fig,x,y,side,side,(o,o,o+2,o+2))
    z=o+(np.arange(1200)+.5)*2/1200
    a=phase(z[None,:],z[:,None])
    if phase is double:
        # The increments at a double vortex can equal pi. Use the exact branch.
        phi=a-2*pi*(np.sin(pi*z[:,None])>0)
    else:
        phi=branch(a,z,pieces)
    assert np.max(abs(np.exp(1j*a)-np.exp(1j*phi)))<1e-8
    rgb=phase_rgb(phi)
    ax.imshow((rgb*255+.5).astype('uint8'),origin="lower",
              extent=(o,o+2,o,o+2),interpolation='none')
    h=2/12
    grid=o+(np.arange(12)+.5)*h
    gx=grid
    if V is RECT:
        gx=np.interp(grid,[0,2/3,4/3,2],[0,.6,1.4,2])
    X,Y=np.meshgrid(gx,grid)
    X,Y=X.ravel(),Y.ravel()
    ok=np.ones_like(X,dtype=bool)
    for px,py in list(keepout)+[(p,q) for p,q,_ in V]:
        ok&=(X-px)**2+(Y-py)**2>(.60*h)**2
    field_arrows(ax,X[ok],Y[ok],phase(X[ok],Y[ok]),h*.69)
    frame(ax,o)
    for px,py,d in V:
        vortex(ax,(px,py),d)
    return ax

def save(fig,name):
    fig.savefig(OUT/(name+'.pdf'),metadata={'Title':name.replace('-',' ').title()})
    plt.close(fig)

def comparison():
    phase=torus(PAIR)
    verify(phase,PAIR,0,(1,0))
    fig=sheet(398,240)
    N,P=(.75,1),(1.25,1)
    for i,(text,l) in enumerate([('Winding arc',r'$\pi\sqrt{17}/2$'),
                                  ('Arc and loop',r'$5\pi/2$')]):
        x=17+201*i
        pieces=[(N,(1,2)),((1,0),P)] if i==0 else [(N,P),((1/3,0),(1/3,2))]
        ax=square(fig,x,46,172,phase,PAIR,pieces)
        caption(fig,x+86,230,text+r'$\quad L='+l[1:],10)
        if i==0:
            cut(ax,N,(1,2))
            cut(ax,(1,0),P)
        else:
            cut(ax,N,P)
            cut(ax,(1/3,0),(1/3,2),heads=(.25,.75))
    # theta is an argument of u with jumps across the cuts, not a Sobolev phase.
    caption(fig,36,12,r'argument $\theta$',9.5)
    ax=chart(fig,68,8,73,8,(0,0,73,8))
    ax.imshow(phase_rgb(np.linspace(0,1,600))[None,:,:],extent=(0,73,0,8),aspect="auto",interpolation="none")
    ax.set_axis_off()
    lg=chart(fig,0,0,398,24,(0,0,398,24))
    lg.set_axis_off()
    field_arrows(lg,[169],[12],[.63],11)
    caption(fig,194,12,r'$u=e^{i\theta}$',10)
    cut(lg,(232,12),(254,12))
    caption(fig,267,12,"cut",9.5)
    for pos,s in [(302,-1),(356,1)]:
        vortex(lg,(pos,12),s)
        caption(fig,pos+15,12,r'$-1$' if s<0 else r'$+1$',9.8)
    save(fig,'torus-cuts')

def matching():
    phase=torus(RECT)
    verify(phase,RECT,0,(1,0))
    fig=sheet(232,232)
    pieces=[((.6,.5),(.6,1.5)),((1.4,1.5),(1.4,2)),((1.4,0),(1.4,.5))]
    labels=[(x+.145*np.sign(x-1),y+.065) for x,y,_ in RECT]
    ax=square(fig,19,17,207,phase,RECT,pieces,keepout=labels)
    for y in [.5,1.5]:
        cut(ax,(.6,y),(1.4,y),BLUE,True,1.58)
    cut(ax,(.6,.5),(.6,1.5))
    cut(ax,(1.4,1.5),(1.4,2))
    cut(ax,(1.4,0),(1.4,.5))
    for i,(x,y,d) in enumerate(RECT):
        tag(ax,(x,y),'$'+('P' if d>0 else 'N')+'_'+str(i%2+1)+'$',
            (6 if x>1 else -6,6),ha='left' if x>1 else 'right')
    save(fig,'matching')

def klein():
    fig=sheet(406,205)
    for i,(phase,V,degrees,title) in enumerate([
            (winding,[],(2,0),r'$e^{2ix}$'),
            (double,DOUBLE,(0,0),r'$f^2/|f|^2$')]):
        verify(phase,V,-.5,degrees)
        x=27+199*i
        q=[(.125,.375),(1.125,-.375)]
        coords=[((a,-.5),(a,1.5)) for a in (0,1)]
        reserved=[(a+.13,b+.08) for a,b,_ in V] if i else q+[(a+.14,b+.08) for a,b in q]
        ax=square(fig,x,17,164,phase,V,coords,-.5,reserved)
        caption(fig,x+82,193,title,11)
        ax.axvline(.5,color=INK,ls=(0,(2.6,2.8)),lw=.84,zorder=3)
        if not i:
            for v in [0,1]:
                cut(ax,(v,-.5),(v,1.5),heads=(.25,.75))
            for pt,label,clr in zip(q,[r'$p$',r'$\tau(p)$'],[BLUE,COLORS[2]]):
                ax.plot(*pt,'o',mfc=clr,mec=PAPER,mew=1.05,markersize=6.5,zorder=6)
                tag(ax,pt,label,(4,6),color=clr)
        else:
            for v,t,d in V:
                tag(ax,(v,t),r'$+2$' if d>0 else r'$-2$',(5,7))
            for a,b in [((1,0),(0,0)),((1,0),(1.5,0)),((-.5,0),(0,0)),
                        ((0,1),(1,1)),((0,1),(-.5,1)),((1.5,1),(1,1))]:
                cut(ax,a,b,heads=(.27,.73) if abs(a[0]-b[0])==1 else (.5,))
    save(fig,'klein')

if __name__=="__main__":
    comparison()
    matching()
    klein()
