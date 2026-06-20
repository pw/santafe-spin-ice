# Exact residual entropy of the Santa Fe artificial spin ice — verification code

This repository contains the integer-exact verification code accompanying the paper
*"Exact residual entropy of the Santa Fe artificial spin ice."* Every quantitative claim in the
paper is reproduced here by direct, independent computation on the original Ising (island) spin
model — nothing is asserted because a model asserted it.

## Contents

- **`spinice_lab.py`** — the lattice and dumbbell-energy core. Encodes square ice, the shakti
  lattice, and the Santa Fe lattice (`santafe_lattice`), each validated against ground truth
  (square ice → Lieb's residual entropy; shakti geometry/ground state/F-model → Catalan value;
  Santa Fe geometry asserted equal to the digitized published figure). Run it to self-check:

  ```
  python3 spinice_lab.py        # exits 0 if all geometry/energy validations pass
  ```

- **`santafe_tm.py`** — the ground-state-counting transfer matrix (tropical-with-multiplicity
  semiring) built on the raw island lattice, with **no** knowledge of the eight-vertex reduction.
  Validated on square ice and shakti (reproduces the brute-force ground-state count 24 on the
  shakti 4×4 torus, and 2G/5π to 1.5×10⁻⁴), then applied to Santa Fe. Run it:

  ```
  python3 santafe_tm.py
  ```

  This prints, among other things:
  - the exact Santa Fe ground-state degeneracies of the (8L)×8 tori
    (498176, 128761069568, 40692250799243264, 13628049763342500233216);
  - that every ground state has exactly 12 Type-B defects per cell (= 3 per plaquette);
  - the width-8 strip residual entropy 0.138480/spin (eigenvalue 128(1333+37√1297));
  - that the GS-restricted builder (z4 = Type I, z3 ∈ {A,B}) reproduces the full-energy counts.

  The decisive cross-check — the width-16 strip entropy, an independent recomputation of a number
  the eight-vertex model *predicts* (0.135226286409470) — uses the "snake" transfer matrix
  (`snake_strip_lambda`), which keeps the working state to a ~2¹⁴ window:

  ```
  python3 -c "import santafe_tm as T, spinice_lab as S; \
      print(T.snake_strip_lambda(S.santafe_lattice, 2, 8, n_iter=12, tol_iters=3)[0])"
  # -> 0.135226286409...  (matches the free-fermion prediction to ~1e-14)
  ```

- **`multiplicity_check.py`** — independently derives/verifies the dimer multiplicities (internal 4,
  external 12) by exhaustively enumerating the ground-state-compatible configurations of a cut patch
  around one plaquette, on the raw island lattice (no eight-vertex input). Prints the defect-number
  histogram and confirms the minimum-defect counts are exactly 4 and 12. See the paper, Appendix C.

- **`make_figure.py`** — regenerates the lattice figure from the encoded coordinates.

## The closed form

The eight-vertex (free-fermion) construction gives the residual entropy per square plaquette as
`s_plaq = ln 4 + (1/8π²) ∫∫ ln[37 + 6√2(cos α + cos β) + 36 cos α cos β] dα dβ`
= 3.0889856888152383…, i.e. `s = s_plaq/23 = 0.1343037256006625…` per spin. This integral is a
two-line numpy quadrature; see the paper, Sec. 4.

## Requirements

Python 3 with `numpy` and `sympy` (the latter only for the exact algebraic-degree diagnostic in
`spinice_lab.py`); `matplotlib` for the figure. See `requirements.txt`.

## What is verified vs. constructed

The eight-vertex *mapping* (its dimer weights and free-fermion identification) is a construction;
this code does not re-derive it. What it does is establish the construction's correctness the hard
way — by reproducing, on the original spin model and to machine precision, every number the
construction predicts, including the width-16 strip entropy, which is not used anywhere in building
the construction. See the paper's Methods section.
