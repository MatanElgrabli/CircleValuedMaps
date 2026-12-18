#!/usr/bin/env python3
"""Write main-nofigures.tex: the paper without figures or tables, as one file.

Every figure environment and the two correspondence tables are removed, and
each sentence that refers to them is rewritten so that it stands without them. Each rewrite must apply
exactly once; if the text changes, the script stops and names the sentence.
Run `python3 nofigures.py && latexmk -pdf main-nofigures.tex` in this folder.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def expand(name):
    t = open(os.path.join(HERE, name if name.endswith('.tex') else name + '.tex'), encoding='utf-8').read()
    return re.sub(r'\\input\{([^}]*)\}', lambda m: expand(m.group(1)), t)


TABLE_FLAT = r"""These objects correspond to those of
Section~\ref{sec:explicit} as follows.
\[
\begin{array}{lll}
\text{flat torus }\R^2/\Lambda&\quad&\text{closed surface }M\\[2pt]
\hline
\rule{0pt}{2.7ex}\text{the plane }\R^2&&\text{the universal cover }X\\
\text{the lattice }\Lambda&&\text{the deck group }G\\
\text{a lattice vector }\mu&&\text{a deck transformation }g\\
\text{its length }|\mu|&&\text{its translation length }\ell(g)\\
\text{a sum of lattice vectors}&&\text{a sum of classes }[g]\in H_1(M;\Z)
\end{array}
\]
"""
TABLE_CURRENTS = r"""The notions used so far translate
as follows.
\[
\begin{array}{lll}
\text{curves}&\quad&\text{currents}\\[2pt]
\hline
\rule{0pt}{2.7ex}\text{an oriented curve}&&\text{a $1$-current }T\\
\text{its endpoints}&&\text{the boundary }\partial T\\
\text{length, with multiplicity and cancellation}&&\text{the mass }\Mass(T)\\
\text{a closed curve}&&\text{a cycle, }\partial T=0\\
\text{a family of curves}&&\text{a sum of currents}\\
\text{a paired connection}&&\text{an anti-invariant current}\\
\text{prescribed winding}&&\text{prescribed values on closed forms}
\end{array}
\]
"""

# (old, new): sentences that cite a figure, rewritten without it
REWRITES = [
    # introduction
    (r"""around a curve, and they have no limit in $W^{1,1}$ as the strip narrows
(Figure~\ref{fig:dipole}).""", r"""around a curve, and they have no limit in $W^{1,1}$ as the strip narrows."""),
    (r"""while on the
sphere it can be (Figure~\ref{fig:levels}).""", r"""while on the
sphere it can be (Section~\ref{sec:proof})."""),
    (r"""loop (Figure~\ref{fig:cut}). The winding arc""", r"""loop. The winding arc"""),
    (r"""Figure~\ref{fig:cut} shows these two connections as cuts. Although $u$""",
     r"""These two connections can also be seen as cuts. Although $u$"""),
    (r"""must jump somewhere. In each panel
$\theta$ is smooth away from the vortices and the red curves, its cuts, and
it jumps by $2\pi$ across them.""", r"""must jump somewhere. One can choose $\theta$ smooth away from the vortices
and from the curves of either connection, its cuts, and jumping by $2\pi$
across them."""),
    (r"""these jumps, so the two panels show two arguments of the same map.""",
     r"""these jumps, so the two connections give two arguments of the same map."""),
    (r"""argument $\theta$ as in the figure, which""", r"""argument $\theta$ as above, which"""),
    # Section 3
    (r"""Both bounds are sharp for the map in Figure~\ref{fig:levels}.""",
     r"""Both bounds are sharp for $w=e^{3\ri\lambda}$ on the unit sphere, where
$\lambda$ is longitude."""),
    (r"""crossing is reversed
(Figure~\ref{fig:dipole}). Thus""", r"""crossing is reversed. Thus"""),
    (r"""The lower row of Figure~\ref{fig:dipole} gives another way to see the
limiting cost.""", r"""The levels of $v_\eps$ give another way to see the limiting cost."""),
    (r"""along the $\lambda_j$,
as in Figure~\ref{fig:gluing}, and""", r"""along the $\lambda_j$, and"""),
    # Section 4
    (r"""$\Sigma(u)=2\pi|p_1-n_1+\mu_u|=2\pi|b|$, as in Figure~\ref{fig:cut}.""",
     r"""$\Sigma(u)=2\pi|p_1-n_1+\mu_u|=2\pi|b|$, as in Example~\ref{ex:torus}."""),
    (r"""the levels of the map of Figure~\ref{fig:levels} are minimal""",
     r"""the levels of $e^{3\ri\lambda}$ are minimal"""),
    (r"""with equal signs at opposite corners
(Figure~\ref{fig:matching}).""", r"""with equal signs at opposite corners."""),
    (r"""the positive real axis (Figure~\ref{fig:octagon}). For $k=1,2,3,4$, let $s_k$
be the orientation-preserving isometry matching the clockwise-arrowed side
labelled $k$ to the counterclockwise-arrowed side labelled $k$, taking $O$ to
its neighbour across the latter.""", r"""the positive real axis. Number its sides $0,\dots,7$ counterclockwise,
starting with that side, and label sides $j$ and $j+2$ by $k$ for
$(j,k)=(0,1),(1,2),(4,3),(5,4)$. For $k=1,2,3,4$, let $s_k$ be the
orientation-preserving isometry that maps side $j+2$ onto side $j$ and $O$
to its neighbour across side $j$."""),
    (r"""Example~\ref{ex:genus2}. Figure~\ref{fig:classes} shows $u$ and such a map
$w$, each with an argument that jumps across its connection, and
Figure~\ref{fig:genus2-3d} shows the same two connections on a genus-two
surface in space.""", r"""Example~\ref{ex:genus2}."""),
    # the correspondence tables, in Sections 4 and 6, said in words
    (TABLE_FLAT, r"""Here $X$, $G$, a deck transformation $g$, its translation length $\ell(g)$
and a sum of classes $[g]\in H_1(M;\Z)$ play the roles of the plane, the
lattice, a lattice vector, its length and a sum of lattice vectors in
Section~\ref{sec:explicit}.
"""),
    (TABLE_CURRENTS, r"""In this language an oriented curve becomes a $1$-current $T$, its endpoints
the boundary $\partial T$, its length (with multiplicity and cancellation)
the mass $\Mass(T)$, a closed curve a cycle, a family of curves a sum of
currents, a paired connection an anti-invariant current, and prescribed
winding prescribed values on closed forms.
"""),
    # Section 5
    (r"""For the right panel of Figure~\ref{fig:klein}, put""", r"""For a second example, put"""),
    (r"""forces the
diagonals in Figure~\ref{fig:gap}.""", r"""forces the
two diagonals, from $q_1$ to $\tau q_2$ and from $q_2$ to $\tau q_1$."""),
]


def main():
    tex = expand('main.tex')
    tex = re.sub(r'\n?\\begin\{figure\}.*?\\end\{figure\}\n?', '\n', tex, flags=re.S)
    for old, new in REWRITES:
        n = tex.count(old)
        if n != 1:
            sys.exit('nofigures.py: expected one match, found %d:\n%s' % (n, old))
        tex = tex.replace(old, new)
    left = re.findall(r'.{0,60}(?:Figure|fig:|\\includegraphics|panel|\\begin\{array\}\{lll\}).{0,40}', tex)
    if left:
        sys.exit('nofigures.py: figure references left:\n' + '\n'.join(left))
    tex = tex.replace('\\usepackage{graphicx}\n', '')
    header = '%% Generated by nofigures.py from main.tex: the paper without figures or tables. Do not edit.\n'
    open(os.path.join(HERE, 'main-nofigures.tex'), 'w', encoding='utf-8').write(header + tex)


if __name__ == '__main__':
    main()
