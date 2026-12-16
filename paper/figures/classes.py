"""Two maps in the same class E(u) on the genus-two surface of Figure 6.

Run with Python, NumPy and Matplotlib to build classes.pdf.

Left: the map u of Figure 6, a vortex pair times one turn across a collar of
the projected axis of s_1. Its cut is the short segment from N_1 to P_1 plus
the closed geodesic, the connection used in Example 5.2. (That example shows
that every minimizing connection contains a closed geodesic; it does not
show that this particular connection is the minimizer.)

Right: a map w with the same vortices whose phase turns once across a thin
lens around a single arc from N_1 to the copy s_1(P_1). The arc
leaves O through the side labelled 1 and comes back through its partner.
The cycle (arc) - (segment) - (closed geodesic) is a boundary, so the two
cut systems have the same class h_u = [s_1] and w lies in E(u)
(Lemma 2.3). Both maps have the same energy Sigma because they lie in one
class; the right cut is longer than the left one.
"""
from pathlib import Path
import numpy as np
from matplotlib.path import Path as MPath
from scipy.spatial import cKDTree
from matplotlib import patheffects as pe
from matplotlib.patches import Polygon
from style import (plt, sheet, chart, phase_rgb, field_arrows, vortex, tag,
                   cut, caption, CUT, COLORS, PAPER)
import octagon as O

pi = np.pi
a, t = O.a, O.t


def s1(z):
    return O.pair(0, z)


def s1_inv(z):
    return (z - t)/(1j - 1j*t*z)


def dist(z, w):
    return 2*np.arctanh(abs((z-w)/(1-np.conj(w)*z)))


# The lifted arc G from n = -a to s_1(p), p = a: a cubic Bezier curve in
# the disc. It crosses side 0 once, below its midpoint, and the part outside
# O lies in s_1(O). Any arc with these endpoints in O and s_1(O) has the
# same class; this one avoids P_1 so that the picture is easy to read.
Q = s1(a+0j)
CTRL = (-a, .05-.38j, .70-.30j, Q)
TAU = np.linspace(0, 1, 4001)[:, None]
G = ((1-TAU)**3*CTRL[0] + 3*(1-TAU)**2*TAU*CTRL[1]
     + 3*(1-TAU)*TAU**2*CTRL[2] + TAU**3*CTRL[3]).ravel()
ARCLEN = np.concatenate([[0], np.cumsum(abs(np.diff(G)))])
LENGTH = ARCLEN[-1]
HYPERBOLIC = np.sum(2*abs(np.diff(G))/(1-abs((G[1:]+G[:-1])/2)**2))
TANGENT = np.gradient(G)
TANGENT /= abs(TANGENT)
TREE = cKDTree(O.xy(G))
EPS, CAP = .35, .035


def fermi(z):
    """(s, d): Euclidean arclength of the nearest point of G from n, and
    signed distance to G, positive on the left."""
    z = np.asarray(z, complex)
    _, i = TREE.query(O.xy(z.ravel()))
    i = i.reshape(z.shape)
    v = z - G[i]
    d = (np.conj(TANGENT[i])*v).imag
    return ARCLEN[i], d


def lens(z):
    """A phase that turns once, right to left, across a lens around G."""
    s, d = fermi(z)
    h = np.minimum(CAP, EPS*np.minimum(s, LENGTH-s))
    inside = (s > 0) & (s < LENGTH) & (abs(d) < h)
    hh = np.where(inside, h, 1.)
    f = 2*pi*(d > 0) - 2*pi*O.transition(d/hh)
    return np.where(inside, f, 0.)


def phase_w(z):
    """Defined on O: the lens and its image under s_1^{-1}."""
    return lens(z) + lens(s1(z)) + 4.1


def octagon_path():
    edges = np.concatenate([O.side(k, np.linspace(-1, 1, 241)) for k in range(8)])
    return MPath(O.xy(edges))


def arc_pieces():
    """The projection of G to O, as two pieces."""
    inside = octagon_path().contains_points(O.xy(G))
    return G[inside], s1_inv(G[~inside])


def degree(f, loop):
    v = np.unwrap(f(loop))
    return (v[-1]-v[0])/(2*pi)


def generator_loop(k, x0=.27*np.exp(.6j), n=4001):
    """A path from x0 to s_k(x0), pulled back into O, a loop in M."""
    z = x0+np.linspace(0, 1, n)*(O.pair(k, x0)-x0)
    edges = np.concatenate([O.side(j, np.linspace(-1, 1, 241)) for j in range(8)])
    out = ~MPath(O.xy(edges)).contains_points(O.xy(z))
    w = O.rot[k]
    # Invert s_k(z) = rot*(iz/rot + t)/(1 + t iz/rot).
    def sk_inv(y):
        v = y/w
        x = (v - t)/(1 - t*v)
        return x*w/1j
    z = np.where(out, sk_inv(z), z)
    return z


def check():
    u = lambda z: O.phase(z)
    # Same vortices: degree -1 at N_1 and +1 at P_1 for both maps.
    circle = .015*np.exp(1j*np.linspace(0, 2*pi, 2001))
    for f in (u, phase_w):
        assert np.isclose(degree(f, -a+circle), -1)
        assert np.isclose(degree(f, a+circle), 1)
    # The lens stays well inside O and its partner tile, away from the vertices.
    first, second = arc_pieces()
    assert np.isclose(abs(s1(second[0]) - first[-1]), 0, atol=5e-3)
    # w agrees across all four side pairings.
    uu = np.linspace(-1, 1, 2049)
    for k in range(8):
        if O.signs[k] == 1:
            z, y = O.side(k+2, uu), O.side(k, -uu)
            assert np.allclose(np.exp(1j*phase_w(z)), np.exp(1j*phase_w(y)), atol=1e-8)
    # Same class: w times the conjugate of u has degree 0 along the four
    # generators [s_k], so it has a real W^{1,1} phase (Lemma 2.3).
    for k in (0, 1, 4, 5):
        loop = generator_loop(k)
        # One jump only, where the path crosses side k into the next tile.
        assert np.sum(abs(np.diff(loop)) > .05) == 1
        du, dw = degree(u, loop), degree(phase_w, loop)
        assert np.isclose(du, dw, atol=1e-6), (k, du, dw)
    assert octagon_path().contains_points(O.xy(second)).all()
    assert np.sum(np.diff(octagon_path().contains_points(O.xy(G)).astype(int)) != 0) == 1
    lengths = (dist(-a+0j, a+0j) + dist(O.start, O.end), HYPERBOLIC)
    assert lengths[0] < lengths[1]
    return lengths


def panel(fig, x, phase, curves, arrows_keepout):
    size = .807
    ax = chart(fig, x, 22, 225, 225, (-size, -size, size, size))
    ax.set_axis_off()
    edges = [O.side(k, np.linspace(-1, 1, 241)) for k in range(8)]
    outline = Polygon(O.xy(np.concatenate(edges)), fc="none", ec="none")
    ax.add_patch(outline)
    n = 1200
    v = size*((np.arange(n)+.5)*2/n-1)
    z = v[None, :]+1j*v[:, None]
    angle = phase(np.where(abs(z) < .85, z, 0j))
    im = ax.imshow(phase_rgb(angle), origin="lower", interpolation="none",
                   extent=(-size, size, -size, size), zorder=0)
    im.set_clip_path(outline)
    grid = np.arange(-8, 9)*.093
    samples = (grid[None, :]+1j*grid[:, None]).ravel()
    mask = abs(samples) < .84
    for direction in O.rot:
        mask &= abs(samples-direction*O.D) > O.B+.048
    mask &= arrows_keepout(samples)
    mask &= ~((abs(samples.real) < .145) & (samples.imag > -.04) & (samples.imag < .118))
    zz = samples[mask]
    field_arrows(ax, zz.real, zz.imag, phase(zz), .058)
    for c in curves:
        ax.plot(c.real, c.imag, lw=1.7, color=CUT, zorder=4,
                path_effects=[pe.withStroke(linewidth=2.8, foreground=PAPER, alpha=.75)])
        for f in (.5,):
            i = int(f*(len(c)-1))
            O.head(ax, c[i], c[i+1]-c[i-1], CUT, 2.7)
    # Labels are set larger than in octagon.py: this figure is printed at
    # 0.85 of its drawn size, with two panels side by side.
    for pos, sign, name in ((-a, -1, r"$N_1$"), (a, 1, r"$P_1$")):
        vortex(ax, (pos, 0), sign)
        tag(ax, (pos, 0), name, (-3 if sign < 0 else 3, 10.5), size=12, ha="center")
    for k, edge in enumerate(edges):
        color = COLORS[O.pairs[k]]
        ax.plot(edge.real, edge.imag, lw=1.3, color=color, zorder=5, solid_capstyle="round")
        O.head(ax, O.side(k, 0), O.signs[k]*1j*O.rot[k], color, 2.5)
        label = O.rot[k]*.735
        ax.text(label.real, label.imag, "$%d$" % (O.pairs[k]+1), color=color,
                fontsize=14, ha="center", va="center")
    return ax


def render(lengths):
    fig = sheet(480, 250)
    axis = O.C+O.R*np.exp(1j*np.linspace(O.theta0, O.theta1, 261))
    segment = np.linspace(-a, a, 50)+0j
    keep_a = lambda z: abs(abs(z-O.C)-O.R) > .051
    panel(fig, 6, O.phase, [segment, axis], keep_a)
    first, second = arc_pieces()

    tree = cKDTree(O.xy(np.concatenate([first, second])))

    def keep_b(z):
        return tree.query(O.xy(z))[0] > .051
    ax = panel(fig, 249, phase_w, [first, second], keep_b)
    caption(fig, 118.5, 11, r"$u$: segment and closed geodesic, length $%.3f$" % lengths[0], 11)
    caption(fig, 361.5, 11, r"$w\in\mathcal{E}(u)$: one arc, length $%.3f$" % lengths[1], 11)
    out = Path(__file__).with_suffix(".pdf")
    fig.savefig(out, metadata={"Title": "Two maps in the same class on the genus-two surface"})


if __name__ == "__main__":
    lengths = check()
    print("lengths", lengths)
    render(lengths)
