# Minimal connections and phase classes of circle-valued Sobolev maps on closed surfaces

- `paper/` holds the paper: `main.tex` with the sections `geometry.tex`, `explicit.tex`,
  `nonorientable.tex` and `general.tex`, and the compiled `main.pdf`. Build it with
  `latexmk -pdf main.tex` in that folder. `main-nofigures.pdf` is the same paper without
  figures or tables; regenerate it with `python3 nofigures.py && latexmk -pdf main-nofigures.tex`.
- `paper/figures/` holds the figures and the Python scripts that draw them (NumPy and
  Matplotlib; `classes.py` also needs SciPy). Run a script from that folder, for example
  `python3 classes.py`; each one writes the PDF of the same name.
- `web/` is the interactive version of the paper. Run `npm install` once there, then
  `python3 build.py`; it reads `paper/main.tex` and writes `web/index.html`. Open that file
  in a browser. `node test-torus.js` and `node test-hyper.js` check the computations
  behind the live figures. The 3D Klein bottles in Figures 9 and 10 and the calibrations
  in Figure 11 are snapshots of the live figures: after building the page, run
  `node snapshots.js` there (it needs Playwright with Chromium) to refresh them.
- `temp.py` is the original exploration script for vector fields on the torus.

Figures 7 and 8 compare two maps in one class E(u) on the genus-two surface of
Figure 6: the map u with the connection used in Example 5.2 (the short segment and a
closed geodesic) and a map w whose argument jumps across a single arc through the sides
labelled 1. The paper proves that every minimizing connection contains a closed geodesic;
it does not prove that this particular connection is the minimizer. `classes.py`
checks numerically that u and w have the same vortices and the same degrees along loops
representing a basis of the first homology, so w lies in E(u).
