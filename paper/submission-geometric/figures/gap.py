"""Strict gap on the thin Klein bottle. Each plot unit equals epsilon = pi/3."""
from pathlib import Path
import numpy as np
from style import INK, sheet, chart, caption, vortex, cut, plt


def rectangle(fig, cx):
    ax = chart(fig, cx-25, 19, 50, 150, (-.5, -1.5, 1.5, 4.5))
    ax.set_facecolor('#e8f1fb')
    ax.axvspan(.5, 1.5, color='#cadbec', lw=0)
    ax.axvline(.5, color='#435369', linewidth=.68, linestyle=(0, (3, 3)))
    for y, j in ((0, 1), (3, 2)):
        vortex(ax, (0, y), -1)
        vortex(ax, (1, y), 1)
        ax.annotate(fr'$q_{j}$', (-.5, y), xytext=(-5, 0),
                    textcoords='offset points', va='center', ha='right', size=10)
        ax.annotate(fr'$\tau q_{j}$', (1.5, y), xytext=(5, 0),
                    textcoords='offset points', va='center', ha='left', size=10)
    # Matching chevrons on opposite sides indicate the two periods.
    for y in [-1.5, 4.5]:
        ax.plot(.5+ax.pt*np.array([-1.6, 1.15, -1.6]),
                y+ax.pt*np.array([-1.92, 0, 1.92]), color=INK, lw=.75,
                clip_on=False, zorder=8)
    for x in [-.5, 1.5]:
        for shift in [-1.6, 1.6]:
            ax.plot(x+ax.pt*np.array([-1.92, 0, 1.92]),
                    1.5+ax.pt*(shift + np.array([-1.6, 1.15, -1.6])),
                    color=INK, lw=.75, clip_on=False, zorder=8)
    return ax


def draw():
    fig = sheet(244, 173)
    left, right = (rectangle(fig, x) for x in (58, 181))
    for y in [0, 3]:
        cut(left, (0, y), (1, y))
    # The reversed deck image of (t,3t) is (-t,3+3t) mod (2,6).
    # Its two pieces meet at opposite corners of this chart.
    cut(right, (0, 0), (1, 3))
    cut(right, (0, 3), (-.5, 4.5))
    cut(right, (1.5, -1.5), (1, 0))
    caption(fig, 58, 5.3, r'(a)  $L=2\varepsilon$')
    caption(fig, 181, 7.5, r'(b)  $L=2\sqrt{\pi^2+\varepsilon^2}$')
    fig.savefig(Path(__file__).with_suffix('.pdf'),
                metadata={'Title': 'Shortest matching and shortest paired matching'})
    plt.close(fig)


if __name__ == '__main__':
    draw()
