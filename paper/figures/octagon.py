"""The genus-two example. Run with Python, NumPy and Matplotlib to build octagon.pdf.

The field is a compactly supported vortex pair times a single turn in a
collar of the projected axis of s_1. The signed hyperbolic distance is
invariant under s_1, and the chosen collar misses the other six sides.
Shading shows a real phase that agrees across all side identifications
and jumps by 2 pi from right to left across each oriented cut.
"""
from pathlib import Path
import numpy as np
from style import (sheet, chart, phase_rgb, field_arrows, vortex, tag, cut,
                   CUT, COLORS, PAPER)
from matplotlib import patheffects as pe
from matplotlib.patches import Polygon

pi = np.pi
rho = np.arccosh(1 + np.sqrt(2))
t = np.tanh(rho)
# The right side lies on a Euclidean circle with centre D and radius B.
D, B = 1/t, 1/np.sinh(rho)
rot = np.exp(1j*pi*np.arange(8)/4)
signs = np.array([1, 1, -1, -1]*2)
pairs = np.array([0, 1, 0, 1, 2, 3, 2, 3])

# The axis of s_1(z) = (iz+t)/(1+itz) lies on the circle |z-C| = R.
C, R = t*(1+1j), np.sqrt(2*t*t - 1)
q = D**2 - 1
x = 1/(D + np.sqrt(D**2-1-q*q))
start, end = x*(q+1j), x*(1+1j*q)
theta0, theta1 = np.angle([start-C, end-C])
width, a = .45, 1/12


def side(k, u):
    """Counterclockwise side, from u=-1 to u=1."""
    return rot[k]*(D - B*np.exp(-1j*pi*u/4))


def pair(k, z):
    w = 1j*z/rot[k]
    return rot[k]*(w+t)/(1+t*w)


def distance(z):
    """Signed Fermi distance, positive to the left of the oriented axis."""
    r2 = z.real**2 + z.imag**2
    return np.arcsinh((2*t*(z.real+z.imag)-1-r2)/(R*(1-r2)))


def transition(u):
    """Smooth step from 0 to 1 on [-1,1], constant outside."""
    s = np.clip(u, -1., 1.)
    return .5+.5*np.tanh(s/np.maximum(1-s*s, 1e-15))


def phase(z):
    # The principal argument jumps on [-a,a]. The cutoff is identically
    # one there and zero before the inradius of the fundamental polygon.
    dipole = np.arctan2(2*a*z.imag, abs(z)**2-a*a)
    dipole *= transition((.39-abs(z))/.24)
    # Lift the winding factor with its only jump on the axis itself.
    # On either outside edge of the collar this contribution is zero.
    d = distance(z)
    return dipole + 2*pi*((d>0) - transition(d/width)) + 4.1


def check():
    assert abs(pair(0, start)-end)<1e-12
    assert np.allclose(distance(np.array([start,end])), 0)
    length = 2*np.arctanh(abs((start-end)/(1-np.conj(end)*start)))
    assert np.isclose(np.cosh(length/2), np.cosh(rho)/np.sqrt(2))
    assert .63 < np.tanh(rho/2)
    # The adjacent side at angle pi/4 is closest to the oriented axis.
    assert width < rho - np.arcsinh(1/R)
    u = np.linspace(-1, 1, 2049)
    for k in range(8):
        if k not in (0, 2):
            assert np.min(abs(distance(side(k,u)))) > width
        if signs[k] == 1:
            z, w = side(k+2, u), side(k, -u)
            assert np.allclose(pair(k,z), w)
            assert np.allclose(phase(z), phase(w), atol=1e-10, rtol=0)
    # Test right-to-left jumps inside the octagon, away from both tips.
    arc = C+R*np.exp(1j*np.linspace(theta0+.01,theta1-.01,49))
    for line, normal in ((np.linspace(-a*.9,a*.9,49),1j),(arc,(C-arc)/R)):
        assert np.allclose(phase(line+1e-9*normal)-phase(line-1e-9*normal),
                           2*pi, atol=1e-6, rtol=0)
    for v, d in ((-a,-1),(a,1)):
        turns = np.unwrap(phase(v+.015*np.exp(1j*pi*u)))
        assert np.isclose(turns[-1]-turns[0], 2*pi*d)
    # Right-to-left traversal of the collar gives one clockwise turn.
    transect = .64*np.exp(1j*pi/4)*np.linspace(0,1,len(u))
    turn = np.unwrap(-2*pi*transition(distance(transect)/width))
    assert np.isclose(turn[-1]-turn[0], -2*pi)


def xy(z):
    return np.stack((z.real,z.imag),axis=-1)


def head(ax, middle, tangent, color, size):
    r = size*ax.pt*tangent/abs(tangent)
    ax.add_patch(Polygon(xy(np.array([middle+r, middle-r+1j*r, middle-r-1j*r])),
                         facecolor=color, edgecolor=color, lw=.2, zorder=6))


def render():
    fig = sheet(225,225)
    size = .807
    ax = chart(fig,0,0,225,225,(-size,-size,size,size))
    ax.set_axis_off()
    edges = [side(k,np.linspace(-1,1,241)) for k in range(8)]
    outline = Polygon(xy(np.concatenate(edges)), fc="none",ec="none")
    ax.add_patch(outline)
    n = 1450
    v = size*((np.arange(n)+.5)*2/n-1)
    z = v[None,:]+1j*v[:,None]
    # Only points inside the fundamental polygon contribute.
    angle = phase(np.where(abs(z)<.85,z,0j))
    im = ax.imshow(phase_rgb(angle),origin="lower",interpolation="none",
                   extent=(-size,size,-size,size),zorder=0)
    im.set_clip_path(outline)

    grid = np.arange(-8,9)*.093
    samples = (grid[None,:]+1j*grid[:,None]).ravel()
    mask = abs(samples)<.84
    for direction in rot:
        mask &= abs(samples-direction*D)>B+.048
    mask &= abs(abs(samples-C)-R)>.051
    mask &= ~((abs(samples.real)<.145)&(samples.imag>-.04)&(samples.imag<.118))
    z = samples[mask]
    field_arrows(ax,z.real,z.imag,phase(z),.058)

    curve = C+R*np.exp(1j*np.linspace(theta0,theta1,261))
    ax.plot(curve.real,curve.imag,lw=1.7,color=CUT,zorder=4,
            path_effects=[pe.withStroke(linewidth=2.8,foreground=PAPER,alpha=.75)])
    for f in (.28,.72):
        point = C+R*np.exp(1j*((1-f)*theta0+f*theta1))
        head(ax,point,1j*(point-C),CUT,2.7)

    cut(ax,(-a,0),(a,0))
    for pos,sign,name in ((-a,-1,r"$N_1$"),(a,1,r"$P_1$")):
        vortex(ax,(pos,0),sign)
        tag(ax,(pos,0),name,(0,9),ha="center")
    for k,edge in enumerate(edges):
        color = COLORS[pairs[k]]
        ax.plot(edge.real,edge.imag,lw=1.3,color=color,zorder=5,solid_capstyle="round")
        head(ax,side(k,0),signs[k]*1j*rot[k],color,2.5)
        label = rot[k]*.724
        ax.text(label.real,label.imag,"$%d$" % (pairs[k]+1),color=color,
                fontsize=10.5,ha="center",va="center")
    fig.savefig(Path(__file__).with_suffix(".pdf"),metadata={"Title":"A genus-two connection with a separate geodesic"})


if __name__=="__main__":
    check()
    render()
