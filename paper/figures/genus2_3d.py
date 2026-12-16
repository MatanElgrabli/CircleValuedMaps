"""The two cut systems of classes.pdf on a genus-two surface in space.

Run with Python, NumPy and Matplotlib to build genus2-3d.pdf. The surface is
a smooth union of two tori, rendered by orthographic ray marching as in
torus3d.py; hidden parts of the curves are dashed. It shows the topology
only: lengths in the paper use the hyperbolic metric of the octagon. The
closed curve is a meridian of the left handle; under a homeomorphism to the
octagon surface of Example 4.3 it plays the role of the axis of s_1.
"""
from pathlib import Path
import numpy as np
from numpy import pi
from matplotlib import patheffects as pe
from matplotlib.patches import Polygon
from style import sheet, chart, vortex, caption, CUT, PAPER, phase_rgb, plt

R, r, CX, K = 1.55, .62, 1.80, .30   # torus radii, centres at (+-CX,0,0), blend
elevation = np.deg2rad(36)
S, C = np.sin(elevation), np.cos(elevation)
EX = np.array([1., 0, 0])
EY = np.array([0, S, C])          # screen up
DIR = np.array([0, C, -S])        # viewing direction, into the screen
width, height = 236, 128
xmax = CX+R+r+.08
ymax = xmax*height/width


def torus_sdf(p, cx):
    q = np.hypot(np.hypot(p[..., 0]-cx, p[..., 1])-R, p[..., 2])
    return q-r


def sdf(p):
    a, b = torus_sdf(p, -CX), torus_sdf(p, CX)
    h = np.clip(.5+.5*(b-a)/K, 0, 1)
    return b*(1-h)+a*h-K*h*(1-h)


def gradient(p, e=1e-5):
    g = np.stack([(sdf(p+e*v)-sdf(p-e*v))/(2*e) for v in np.eye(3)], -1)
    return g/np.linalg.norm(g, axis=-1, keepdims=True)


def screen(p):
    return p@EX, p@EY, -(p@DIR)


def depth(X, Y, tol=1e-6):
    """Depth (towards the viewer) of the first surface point on each ray."""
    shape = np.shape(X)
    X, Y = np.ravel(X), np.ravel(Y)
    t = np.full(X.shape, -6.)
    hit = np.zeros(X.shape, bool)
    i = np.arange(X.size)
    for _ in range(400):
        if not i.size:
            break
        p = X[i, None]*EX+Y[i, None]*EY+t[i, None]*DIR
        d = sdf(p)*.8
        t[i] += d
        hit[i[d < tol]] = True
        i = i[(d >= tol) & (t[i] < 6)]
    out = np.where(hit, -t, -np.inf)
    return out.reshape(shape)


def surface(n=1300):
    m = round(n*ymax/xmax)
    X, Y = np.meshgrid(xmax*((np.arange(n)+.5)*2/n-1), ymax*((np.arange(m)+.5)*2/m-1))
    D = depth(X, Y, 2e-5)
    mask = np.isfinite(D)
    p = X[mask, None]*EX+Y[mask, None]*EY-D[mask, None]*DIR
    nrm = gradient(p)
    nx, ny, nd = nrm@EX, nrm@EY, -(nrm@DIR)
    light = -.39*nx+.72*ny+.574*nd
    sky = (nrm[:, 2]+1)/2
    # Occlusion on the inner walls of the two holes.
    inner = np.zeros(len(p))
    for cx in (-CX, CX):
        rad = np.hypot(p[:, 0]-cx, p[:, 1])
        inner = np.maximum(inner, ((R-rad)/r).clip(0, 1)*(np.hypot(rad-R, p[:, 2]) < r+.05))
    shade = .84-.48*(.5+.5*light)-.30*sky+.33*inner**2/4+.08*(1-nd)**3
    rgb = phase_rgb(shade, 0, 1)
    rgb *= (1-.21*(1-nd)**5)[:, None]
    image = np.zeros((m, n, 4), np.uint8)
    image[mask, :3] = (255*rgb.clip(0, 1)+.5).astype(np.uint8)
    image[mask, 3] = 255
    return image


def on_surface(u, v):
    """Left torus coordinates, projected onto the blended surface."""
    p = np.stack([-CX+(R+r*np.cos(v))*np.cos(u), (R+r*np.cos(v))*np.sin(u), r*np.sin(v)], -1)
    for _ in range(6):
        p = p-sdf(p)[..., None]*gradient(p)
    assert np.max(abs(sdf(p))) < 1e-7
    return p


def oriented_path(ax, p, heads):
    X, Y, D = screen(p)
    coords = np.stack((X, Y), axis=1)
    visible = D >= depth(X, Y, 1e-8)-.004
    if np.allclose(coords[0], coords[-1]) and not visible.all():
        seam = np.flatnonzero(np.diff(visible))[0]+1
        arc = np.r_[seam:len(X)-1, 0:seam+1]
        X, Y, visible, coords = X[arc], Y[arc], visible[arc], coords[arc]
        heads = [(f-seam/(len(p)-1)) % 1 for f in heads]
    breaks = np.r_[0, np.flatnonzero(np.diff(visible))+1, X.size]
    for show in (False, True):
        for i, j in zip(breaks[:-1], breaks[1:]):
            if visible[i] != show or j-i < 2:
                continue
            weight = 1.85 if show else 1.28
            ax.plot(X[i:j+1], Y[i:j+1], color=CUT, lw=weight,
                    linestyle="-" if show else (0, (2.5, 2.3)),
                    solid_capstyle="round", dash_capstyle="round", zorder=4 if show else 2,
                    path_effects=[pe.withStroke(linewidth=weight+1.1, foreground=PAPER, alpha=.85)])
    for f in heads:
        i = round(f*(len(X)-1))
        assert visible[i], f
        v = coords[i+1]-coords[i-1]
        v *= 2.65*ax.pt/np.linalg.norm(v)
        n = np.array([-v[1], v[0]])
        q = coords[i]
        ax.add_patch(Polygon([q+v, q-v+n, q-v-n], facecolor=CUT, edgecolor=CUT, lw=.25, zorder=5))
    return visible


UN, UP, V0, UL = 1.5*pi-.42, 1.5*pi+.42, .55, 1.05*pi


def curves():
    t = np.linspace(0, 1, 4001)
    segment = on_surface(UN+(UP-UN)*t, V0+0*t)
    meridian = on_surface(UL+0*t, V0+2*pi*t)
    helix = on_surface(UN+(UP-UN)*t, V0+2*pi*t)
    return segment, meridian, helix


def render():
    fig = sheet(2*width+12, height+22)
    image = surface()
    segment, meridian, helix = curves()
    ends = on_surface(np.array([UN, UP]), np.array([V0, V0]))
    for i in range(2):
        ax = chart(fig, 4+(width+4)*i, 20, width, height, (-xmax, -ymax, xmax, ymax))
        ax.set_axis_off()
        ax.imshow(image, extent=(-xmax, xmax, -ymax, ymax), interpolation="none", origin="lower")
        if i == 0:
            assert oriented_path(ax, segment, [.5]).all()
            assert not oriented_path(ax, meridian, [.04]).all()
        else:
            assert not oriented_path(ax, helix, [.08, .93]).all()
        for q, sign in zip(ends, (-1, 1)):
            X, Y, _ = screen(q)
            vortex(ax, (X, Y), sign)
    caption(fig, 4+width/2, 10, r"$u$: segment $N_1P_1$ and a closed curve around the handle", 9)
    caption(fig, 8+1.5*width, 10, r"$w\in\mathcal{E}(u)$: one arc that turns around the handle", 9)
    out = Path(__file__).resolve().with_name("genus2-3d.pdf")
    fig.savefig(out, metadata={"Title": "Two cut systems of one class on a genus-two surface"})
    plt.close(fig)


if __name__ == "__main__":
    render()
