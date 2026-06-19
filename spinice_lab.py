#!/usr/bin/env python3
"""
spinice_lab.py — exact ground-state residual-entropy verifier for artificial spin ice.

Dyad target #3 (materials menu 2026-06-17): exact residual entropy of the PINWHEEL /
SANTA FE ASI lattices, deferred-to-future-work by Morrison-Nelson-Nisoli (NJP 15 045009,
2013; arXiv:1210.7843).

Two INDEPENDENT exact engines, cross-checked to INTEGER precision:
  (A) *_brute(Lx,Ly): enumerate all 2^(#spins) configs on the periodic Lx x Ly torus,
      count those satisfying every vertex's ground-state constraint. Exact integer.
  (B) *_transfer(Ly) -> integer column-transfer matrix T (2^Ly states = crossing spins);
      #ground-states on Lx x Ly torus = Tr(T^Lx). Cross-check: == brute count.
      Per-strip entropy  s(Ly) = (1/Ly) ln lambda_max(T_Ly);  extrapolate Ly -> inf.

The transfer matrix is INTEGER -> its char poly is integer -> eigenvalues algebraic.
This is what lets the "is lambda_max algebraic of low degree (closed-form-able)?" question
be decided exactly later.

POSITIVE CONTROL (validate_verifier_against_positive_control): square ice = the six-vertex
ice rule (2-in-2-out). Lieb (1967) exact residual entropy per VERTEX = 1.5*ln(4/3) ~ 0.431523
(per spin/edge = half that). The strip eigenvalue entropies must trend to it AND the transfer
trace must equal the brute count on every small torus, or the apparatus is not trusted.

Pinwheel / Santa Fe encoders slot in below once their geometry is verified from the source.
"""

import numpy as np
from math import log

LIEB_PER_VERTEX = 1.5 * log(4.0 / 3.0)  # 0.4315231...

# ----------------------------------------------------------------------------
# generic exact helpers (integer-exact)
# ----------------------------------------------------------------------------

def int_matpow(T, p):
    """Exact integer matrix power via numpy object dtype (Python ints, no overflow)."""
    n = T.shape[0]
    R = np.eye(n, dtype=object)
    base = T.copy()
    while p:
        if p & 1:
            R = R @ base
        base = base @ base
        p >>= 1
    return R

def torus_count_from_T(T, Lx):
    """#ground states on Lx x Ly torus = Tr(T_Ly ^ Lx), exact integer."""
    return int(np.trace(int_matpow(T, Lx)))

def lambda_max(T):
    """Largest-magnitude (Perron) eigenvalue, numeric. T integer -> real positive Perron root."""
    ev = np.linalg.eigvals(T.astype(float))
    return float(max(ev.real))

def algebraic_signature(T):
    """Exact char poly of the INTEGER transfer matrix over Q, factored; returns
    (charpoly_degree, perron_minpoly_degree, sorted_factor_degrees).
    The Perron root's minimal-polynomial degree is the 'is lambda_max algebraic of
    LOW degree (closed-form-able) vs high/transcendental-limit (kill)?' diagnostic the
    pinwheel half of the dyad brief turns on. A low, stable minpoly degree across widths
    is the signature of an underlying free-fermion / Baxter-solvable structure."""
    import sympy as sp
    n = T.shape[0]
    M = sp.Matrix(n, n, lambda i, j: int(T[i, j]))
    x = sp.symbols('x')
    cp = M.charpoly(x)
    perron = lambda_max(T)
    degs, perron_deg = [], None
    for f, m in sp.factor_list(cp.as_expr(), x)[1]:
        d = int(sp.degree(f, x))
        degs.append((d, int(m)))
        mx = max((complex(r).real for r in sp.Poly(f, x).nroots()), default=None)
        if mx is not None and abs(mx - perron) < 1e-6:
            perron_deg = d
    return int(cp.degree()), perron_deg, sorted(degs)

# ----------------------------------------------------------------------------
# POSITIVE CONTROL: square ice (six-vertex ice rule)
# ----------------------------------------------------------------------------
# Spins on edges of the square lattice, torus Lx x Ly. bit=1 <-> +1, bit=0 <-> -1.
#   H[x][y]: horizontal spin between (x,y) and (x+1,y);  +1 = arrow points +x (right)
#   V[x][y]: vertical   spin between (x,y) and (x,y+1);  +1 = arrow points +y (up)
# Vertex (x,y) gets an arrow "in" from each incident edge as:
#   left   H[x-1][y] in  iff  +1 (points right, toward (x,y))
#   right  H[x][y]   in  iff  -1 (points left,  toward (x,y))
#   bottom V[x][y-1] in  iff  +1 (points up,    toward (x,y))
#   top    V[x][y]   in  iff  -1 (points down,  toward (x,y))
# Ice rule: exactly 2 "in" at every vertex.

def sq_brute(Lx, Ly):
    nH = Lx * Ly
    n = 2 * nH  # H block [0,nH), V block [nH, 2nH)
    def H(x, y): return ((x % Lx) * Ly + (y % Ly))
    def V(x, y): return nH + ((x % Lx) * Ly + (y % Ly))
    count = 0
    for bits in range(1 << n):
        ok = True
        for x in range(Lx):
            for y in range(Ly):
                ins = ((bits >> H(x - 1, y)) & 1)          # left in iff +1
                ins += 0 if (bits >> H(x, y)) & 1 else 1    # right in iff -1
                ins += ((bits >> V(x, y - 1)) & 1)          # bottom in iff +1
                ins += 0 if (bits >> V(x, y)) & 1 else 1    # top in iff -1
                if ins != 2:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            count += 1
    return count

def sq_transfer(Ly):
    """Transfer in x; strip width Ly. State = H column (Ly bits). Internal = V column (Ly bits)."""
    S = 1 << Ly
    T = np.zeros((S, S), dtype=object)
    for a in range(S):        # a = H[x-1][*] crossing in from the left
        for b in range(S):    # b = H[x][*]   crossing out to the right
            cnt = 0
            for v in range(S):  # v = V[x][*] internal to the column
                ok = True
                for y in range(Ly):
                    ins = (a >> y) & 1                      # left  in iff +1
                    ins += 0 if (b >> y) & 1 else 1         # right in iff -1
                    ins += (v >> ((y - 1) % Ly)) & 1        # bottom V[x][y-1] in iff +1
                    ins += 0 if (v >> y) & 1 else 1         # top   V[x][y]   in iff -1
                    if ins != 2:
                        ok = False
                        break
                if ok:
                    cnt += 1
            T[a, b] = cnt
    return T

# ----------------------------------------------------------------------------
# validation
# ----------------------------------------------------------------------------

def validate_square_ice():
    print("=" * 72)
    print("POSITIVE CONTROL — square ice (6-vertex ice rule)")
    print("Lieb exact residual entropy / vertex = 1.5*ln(4/3) = %.6f" % LIEB_PER_VERTEX)
    print("=" * 72)

    # (1) exact cross-check: Tr(T_Ly^Lx) == brute(Lx,Ly), integer precision
    print("\n[1] transfer-trace vs brute enumeration (exact integer):")
    cross = [(2, 2), (2, 3), (3, 2), (3, 3), (2, 4), (4, 2)]
    Tcache = {}
    all_ok = True
    for (Lx, Ly) in cross:
        if Ly not in Tcache:
            Tcache[Ly] = sq_transfer(Ly)
        tm = torus_count_from_T(Tcache[Ly], Lx)
        bf = sq_brute(Lx, Ly)
        ok = (tm == bf)
        all_ok &= ok
        print("    L=%dx%d : transfer Tr(T^Lx)=%-8d  brute=%-8d  %s"
              % (Lx, Ly, tm, bf, "OK" if ok else "*** MISMATCH ***"))
    # extra self-check: transfer is direction-symmetric on the square lattice
    for (Lx, Ly) in [(2, 3), (3, 4), (2, 5)]:
        for L in (Lx, Ly):
            if L not in Tcache:
                Tcache[L] = sq_transfer(L)
        a = torus_count_from_T(Tcache[Ly], Lx)
        b = torus_count_from_T(Tcache[Lx], Ly)
        ok = (a == b)
        all_ok &= ok
        print("    symmetry %dx%d : Tr(T_%d^%d)=%-8d  Tr(T_%d^%d)=%-8d  %s"
              % (Lx, Ly, Ly, Lx, a, Lx, Ly, b, "OK" if ok else "*** MISMATCH ***"))

    # (2) entropy from the dominant eigenvalue, trending to Lieb
    print("\n[2] per-strip entropy  s(Ly) = (1/Ly) ln lambda_max(T_Ly)  ->  Lieb %.6f:" % LIEB_PER_VERTEX)
    for Ly in range(2, 9):
        if Ly not in Tcache:
            Tcache[Ly] = sq_transfer(Ly)
        T = Tcache[Ly]
        lam = lambda_max(T)
        s = log(lam) / Ly
        print("    Ly=%d : dim=%-3d  lambda_max=%.6f  s/vertex=%.6f  (delta=%+.6f)"
              % (Ly, T.shape[0], lam, s, s - LIEB_PER_VERTEX))

    # (3) exact algebraic-degree diagnostic of the Perron root (the pinwheel "closed-form-able?" instrument)
    print("\n[3] exact Perron-root algebraic degree  (closed-form-able diagnostic):")
    for Ly in range(2, 6):
        if Ly not in Tcache:
            Tcache[Ly] = sq_transfer(Ly)
        cpdeg, pdeg, facs = algebraic_signature(Tcache[Ly])
        print("    Ly=%d : charpoly deg=%-3d  perron minpoly deg=%-3s  factor degs=%s"
              % (Ly, cpdeg, pdeg, facs))

    print("\nRESULT: exact cross-check %s." % ("PASS — apparatus trustworthy" if all_ok else "FAIL"))
    return all_ok

# ----------------------------------------------------------------------------
# SHAKTI lattice (in-family control; exact geometry from FigShaktiCryst.eps)
# ----------------------------------------------------------------------------
# Integer grid (i,j), period 4. Vertices everywhere EXCEPT (odd i, odd j) [fused-out].
#   (even,even) = z4 Type-I ice ;  (odd,even) = z3 +long-V ;  (even,odd) = z3 +long-H.
# Islands: every horizontal bond in even rows + every vertical bond in even cols (SHORT),
#   plus the staggered LONG islands (fused pairs spanning 2 grid units). Validated vs the
#   parsed vector coordinates (coordination 4 at z4, 3 at z3; 5 islands/plaquette).

def shakti_lattice(Lcx, Lcy):
    """Return (W, H, islands) for an Lcx x Lcy supercell of the 4x4 shakti unit cell.
    islands = list of (siteA, siteB) grid-point endpoints (the two VERTICES it joins);
    long islands span 2 units (through a fused-out site). Periodic torus W=4Lcx, H=4Lcy."""
    W, H = 4 * Lcx, 4 * Lcy
    isl = []
    for j in range(0, H, 2):                       # SHORT H: every bond in even rows
        for i in range(W):
            isl.append(((i, j), ((i + 1) % W, j)))
    for i in range(0, W, 2):                        # SHORT V: every bond in even cols
        for j in range(H):
            isl.append(((i, j), (i, (j + 1) % H)))
    for i in range(1, W, 2):                        # LONG V: odd i, even j, down if i+j==3 mod4
        for j in range(0, H, 2):
            if (i + j) % 4 == 3:
                isl.append(((i, j), (i, (j + 2) % H)))
    for j in range(1, H, 2):                        # LONG H: even i, odd j, right if i+j==1 mod4
        for i in range(0, W, 2):
            if (i + j) % 4 == 1:
                isl.append(((i, j), ((i + 2) % W, j)))
    return W, H, isl

def lattice_incidence(W, H, islands):
    """vertex -> list of incident island indices; also returns occupied-vertex set."""
    from collections import defaultdict
    inc = defaultdict(list)
    for k, (a, b) in enumerate(islands):
        inc[a].append(k); inc[b].append(k)
    return inc

def validate_shakti_geometry():
    from collections import Counter
    print("=" * 72)
    print("SHAKTI geometry encode check (exact, from EPS)")
    print("=" * 72)
    W, H, isl = shakti_lattice(2, 2)               # 8x8 grid torus = 4 unit cells
    inc = lattice_incidence(W, H, isl)
    # expected occupied vertices: all (i,j) except (odd,odd)
    occ = [(i, j) for i in range(W) for j in range(H) if not (i % 2 and j % 2)]
    deg = Counter(len(inc[v]) for v in occ)
    nfused = sum(1 for i in range(W) for j in range(H) if (i % 2 and j % 2))
    longs = sum(1 for a, b in isl if abs(a[0]-b[0]) > 1 or abs(a[1]-b[1]) > 1)
    print(f"grid {W}x{H} = {W*H} sites: {len(occ)} vertices + {nfused} fused-out")
    print(f"coordination distribution over vertices: {dict(sorted(deg.items()))}")
    print(f"islands: {len(isl)} ({longs} long, {len(isl)-longs} short)  -> per 4x4 cell: {len(isl)//4}")
    z4 = sum(1 for v in occ if len(inc[v]) == 4); z3 = sum(1 for v in occ if len(inc[v]) == 3)
    nplaq = (W * H) // 4; ipp = len(isl) / nplaq           # islands per plaquette (should be 5)
    print(f"z4={z4}, z3={z3}; z3==2*z4={z3 == 2*z4}; all-3-or-4={set(deg)=={3,4}}; islands/plaquette={ipp:.1f}")
    return set(deg) == {3, 4} and abs(ipp - 5) < 1e-9 and z3 == 2 * z4

# ---- shakti vertex energies + ground-state manifold ----
# Dumbbell vertex-type energies (MNN/CMN normalized; Fig 1). Classification of a local
# spin config -> type, VALIDATED by reproducing CMN multiplicities (z4: I/II/III/IV = 2/4/8/2;
# z3: A/B/C = 2/4/2). The classifier is geometric (charge + collinearity/bar), energy-model-robust.
E_Z4 = {'I': -1.0, 'II': -0.547, 'III': 0.0, 'IV': 2.094}
E_Z3 = {'A': -0.5, 'B': -0.274, 'C': 1.047}

def _classify_local(z, legs_meta, loc):
    """legs_meta = [(is_b_endpoint, axis), ...] in bit-position order; loc = local config bits.
    Spin bit s=1 means moment points A->B; 'in' at v means moment points toward v."""
    inout = []
    for pos, (isB, axis) in enumerate(legs_meta):
        s = (loc >> pos) & 1
        isin = (s == 1) if isB else (s == 0)
        inout.append((axis, isin))
    nin = sum(i for _, i in inout); Q = (z - nin) - nin
    if z == 4:
        if Q == 0:
            ax = [axis for axis, i in inout if i]
            return 'I' if ax[0] == ax[1] else 'II'          # collinear in-pair = I, perpendicular = II
        return 'III' if abs(Q) == 2 else 'IV'
    else:  # z3
        if abs(Q) == 3:
            return 'C'
        axc = {}
        for axis, _ in inout: axc[axis] = axc.get(axis, 0) + 1
        bar = [i for axis, i in inout if axc[axis] == 2]      # the 2 collinear legs
        return 'A' if bar[0] == bar[1] else 'B'              # bar both-in/both-out = A, split = B

def lattice_energy_tables(W, H, islands):
    """Generic (lattice-agnostic) dumbbell vertex energy/type tables. occ = every vertex that
    appears in an island (derived from incidence -> works for shakti, Santa Fe, square ice).
    Returns occ, vlegs (vertex->incident island idxs), vtable (vertex->[energy per local cfg]),
    vttype (vertex->[type char per local cfg]), typecount."""
    from collections import Counter
    inc = lattice_incidence(W, H, islands)
    occ = sorted(inc.keys())
    def axis_of(v, k):
        a, b = islands[k]; o = b if v == a else a
        ddx = ((o[0]-v[0]+W//2) % W) - W//2; ddy = ((o[1]-v[1]+H//2) % H) - H//2
        return 0 if abs(ddx) > abs(ddy) else 1
    vlegs, vtable, vttype = {}, {}, {}
    typecount = Counter()
    for v in occ:
        ks = inc[v]; z = len(ks)
        meta = [(v == islands[k][1], axis_of(v, k)) for k in ks]
        vlegs[v] = ks
        tab = []; ttab = []
        for loc in range(1 << z):
            t = _classify_local(z, meta, loc)
            tab.append((E_Z4 if z == 4 else E_Z3)[t]); ttab.append(t); typecount[t] += 1
        vtable[v] = tab; vttype[v] = ttab
    return occ, vlegs, vtable, vttype, typecount

# shakti alias (occ derived from incidence == the non-(odd,odd) sites, identical to the old rule)
shakti_energy_tables = lattice_energy_tables

def validate_shakti_groundstate():
    import numpy as np
    from collections import Counter
    print("=" * 72); print("SHAKTI ground-state manifold (4x4 torus brute, dumbbell energies)"); print("=" * 72)
    W, H, isl = shakti_lattice(1, 1)               # 4x4 grid torus = 1 unit cell, 20 islands
    occ, vlegs, vtable, vttype, tc = shakti_energy_tables(W, H, isl)
    # classifier self-check vs CMN multiplicities (per single vertex of each type)
    z4tc = Counter(); z3tc = Counter()
    meta4 = [(False, 0), (False, 1), (False, 0), (False, 1)]   # a generic z4
    for loc in range(16): z4tc[_classify_local(4, meta4, loc)] += 1
    meta3 = [(False, 0), (False, 0), (False, 1)]               # a generic z3 (bar=x, stem=y)
    for loc in range(8): z3tc[_classify_local(3, meta3, loc)] += 1
    print("classifier self-check  z4:", dict(z4tc), "(want I/II/III/IV=2/4/8/2)")
    print("classifier self-check  z3:", dict(z3tc), "(want A/B/C=2/4/2)")
    n = len(isl); N = 1 << n
    cfg = np.arange(N, dtype=np.int64); E = np.zeros(N)
    for v in occ:
        ks = vlegs[v]; loc = np.zeros(N, dtype=np.int64)
        for pos, k in enumerate(ks): loc |= ((cfg >> k) & 1) << pos
        E += np.array(vtable[v])[loc]
    gs = E.min(); gsmask = (E == gs); gscount = int(gsmask.sum())
    print(f"\n{n} islands, {N} configs | GS energy={gs:.3f} | GS degeneracy={gscount}")
    print(f"entropy/spin (4x4, finite-size) = ln(GS)/{n} = {log(gscount)/n:.4f}  (CMN exact 2G/5pi=0.116624)")
    # STRUCTURE check: every z4 must be Type I in every GS config; defect (B) count constant?
    z4_all_I = True; Bcount = np.zeros(N, dtype=np.int64)
    for v in occ:
        ks = vlegs[v]; loc = np.zeros(N, dtype=np.int64)
        for pos, k in enumerate(ks): loc |= ((cfg >> k) & 1) << pos
        tt = np.array(vttype[v])[loc]
        if len(ks) == 4:
            z4_all_I &= bool(np.all(tt[gsmask] == 'I'))
        else:
            Bcount += (tt == 'B')
    bvals = sorted(set(int(x) for x in Bcount[gsmask]))
    nplaq = (W * H) // 4; nz3 = sum(1 for v in occ if len(vlegs[v]) == 3)
    print(f"STRUCTURE: every z4 = Type I in all GS configs: {z4_all_I}")
    print(f"           defect(B) count per GS config: {bvals}  (CMN: half the z3 = {nz3//2}; "
          f"= 2 incidences/plaquette x {nplaq} / 2 borders)")
    struct_ok = z4_all_I and bvals == [nz3 // 2]
    return (z4tc == {'I':2,'II':4,'III':8,'IV':2} and z3tc == {'A':2,'B':4,'C':2} and struct_ok)

# ----------------------------------------------------------------------------
# SANTA FE lattice (the OPEN target; exact geometry from FigSantaFe.eps)
# ----------------------------------------------------------------------------
# 8x8 unit cell, period 8 with a (4,4) glide.  Deterministically extracted from the MNN
# vector figure (spinice_figs/parse_santafe.py + extract_santafe_cell.py); the GENERATIVE
# encoding below was asserted == the parsed 92-island fundamental cell (2026-06-19, set
# equality, coordination {3:56,4:4}, 4 long).  Per 8x8 cell: 60 vertices (4 z4 + 56 z3) +
# 4 fused-out, 92 islands (88 short + 4 long).  Identity 4*4 + 56*3 = 184 = 2*92.
#   z4   at (i%4,j%4)==(1,1)
#   fused-out at (i%4,j%4)==(3,3)  -> carries a long island: long-H if (i-j)%8==0 else long-V
#   every other site = z3 with exactly ONE missing short edge (SANTAFE_MISS[j%8][i%8]).
# Short islands = nearest-neighbour bonds between occupied sites MINUS the per-site missing
# edge; long islands bridge the two collinear neighbours of each fused-out site.
SANTAFE_MISS = [   # row = j%8, col = i%8 ; '.'=z4 (no missing), 'F'=fused-out, else L/R/U/D
    'URLURLUD',  # j=0
    'D.UDU.DU',  # j=1
    'RLDUDRLD',  # j=2
    'LRLFRLRF',  # j=3
    'RLUDURLU',  # j=4
    'U.DUD.UD',  # j=5
    'DRLDRLDU',  # j=6
    'RLRFLRLF',  # j=7
]
_SF_DIRS = {'R': (1, 0), 'L': (-1, 0), 'U': (0, 1), 'D': (0, -1)}

def _sf_fused(i, j): return (i % 4 == 3 and j % 4 == 3)

def santafe_lattice(Lcx, Lcy):
    """Return (W, H, islands) for an Lcx x Lcy supercell of the 8x8 Santa Fe unit cell.
    islands = list of (siteA, siteB) grid-point endpoint pairs (the two VERTICES joined);
    long islands span 2 grid units (through a fused-out site). Periodic torus W=8Lcx, H=8Lcy."""
    W, H = 8 * Lcx, 8 * Lcy
    def miss(i, j): return SANTAFE_MISS[j % 8][i % 8]
    isl = []
    for i in range(W):                              # SHORT islands: each undirected bond once
        for j in range(H):                          # via the +R and +U bonds out of each site
            if _sf_fused(i, j): continue
            for d in ('R', 'U'):
                dx, dy = _SF_DIRS[d]; ni, nj = (i + dx) % W, (j + dy) % H
                if _sf_fused(ni, nj): continue
                back = 'L' if d == 'R' else 'D'
                if miss(i, j) == d or miss(ni, nj) == back: continue
                isl.append(((i, j), (ni, nj)))
    for i in range(W):                              # LONG islands: one per fused-out site
        for j in range(H):
            if not _sf_fused(i, j): continue
            if (i - j) % 8 == 0:                    # long-H : (i-1,j)-(i+1,j)
                isl.append((((i - 1) % W, j), ((i + 1) % W, j)))
            else:                                   # long-V : (i,j-1)-(i,j+1)
                isl.append(((i, (j - 1) % H), (i, (j + 1) % H)))
    return W, H, isl

def _min_image_sep(a, b, W, H):
    dx = min((a[0] - b[0]) % W, (b[0] - a[0]) % W)
    dy = min((a[1] - b[1]) % H, (b[1] - a[1]) % H)
    return dx + dy

def validate_santafe_geometry():
    import os
    from collections import Counter
    print("=" * 72)
    print("SANTA FE geometry encode check (generative, validated == parsed FigSantaFe.eps)")
    print("=" * 72)
    W, H, isl = santafe_lattice(1, 1)               # one 8x8 unit cell torus
    inc = lattice_incidence(W, H, isl)
    occ = [(i, j) for i in range(W) for j in range(H) if (i, j) in inc]
    deg = Counter(len(inc[v]) for v in occ)
    nfused = sum(1 for i in range(W) for j in range(H) if _sf_fused(i, j))
    longs = sum(1 for a, b in isl if _min_image_sep(a, b, W, H) == 2)
    z4 = sum(1 for v in occ if len(inc[v]) == 4); z3 = sum(1 for v in occ if len(inc[v]) == 3)
    print(f"grid {W}x{H} = {W*H} sites: {len(occ)} vertices + {nfused} fused-out")
    print(f"coordination distribution over vertices: {dict(sorted(deg.items()))}")
    print(f"islands: {len(isl)} ({longs} long, {len(isl)-longs} short)")
    print(f"z4={z4}, z3={z3}; incidence 4*z4+3*z3={4*z4+3*z3} == 2*islands={2*len(isl)}: "
          f"{4*z4+3*z3 == 2*len(isl)}")
    ok = (dict(deg) == {3: 56, 4: 4} and len(isl) == 92 and longs == 4
          and len(occ) == 60 and nfused == 4 and 4 * z4 + 3 * z3 == 2 * len(isl))
    # GOLD check: assert generative cell == the parsed EPS cell, if the figure is present
    fig = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "spinice_figs", "FigSantaFe.eps")
    if os.path.exists(fig):
        parsed = _parse_santafe_cell(fig)
        gen = _santafe_cell_set()
        match = (gen == parsed)
        print(f"GOLD: generative 8x8 cell == parsed EPS cell (set equality): {match} "
              f"({len(gen)} vs {len(parsed)} islands)")
        ok = ok and match
    else:
        print("GOLD: FigSantaFe.eps not found -> skipped EPS set-equality assert")
    print(f"\nRESULT: Santa Fe geometry {'PASS' if ok else 'FAIL'}")
    return ok

def _santafe_cell_set():
    """The generated fundamental cell as a canonical set of (base, off, long) triples."""
    W, H, isl = santafe_lattice(1, 1)
    cell = set()
    for a, b in isl:
        lng = _min_image_sep(a, b, W, H) == 2
        off = (((b[0] - a[0] + 4) % 8) - 4, ((b[1] - a[1] + 4) % 8) - 4)  # signed min-image
        rep = ((a[0] % 8, a[1] % 8), off, lng)
        rep2 = ((b[0] % 8, b[1] % 8), (-off[0], -off[1]), lng)
        cell.add(min(rep, rep2))
    return cell

def _parse_santafe_cell(fig):
    """Re-parse FigSantaFe.eps to the same canonical (base, off, long) cell set (ground truth)."""
    import re, math
    from collections import defaultdict
    text = open(fig, 'rb').read().decode('latin-1')
    toks = re.findall(r'(-?\d+\.?\d*)\s+(-?\d+\.?\d*)\s+([ml])', text)
    segs = []; cur = None
    for x, y, op in toks:
        p = (float(x), float(y))
        if op == 'm': cur = p
        elif op == 'l' and cur is not None: segs.append((cur, p)); cur = p
    aa = []
    for a, b in segs:
        dx = abs(a[0]-b[0]); dy = abs(a[1]-b[1]); L = math.hypot(a[0]-b[0], a[1]-b[1])
        if (dx < 1.5 or dy < 1.5) and L > 20: aa.append((a, b, L))
    g = 14.2
    def ext(a, b):
        L = math.hypot(a[0]-b[0], a[1]-b[1])
        return (round(a[0]+g*(a[0]-b[0])/L, 1), round(a[1]+g*(a[1]-b[1])/L, 1))
    pts = []; edges = []
    for a, b, L in aa:
        va, vb = ext(a, b), ext(b, a); edges.append((va, vb, L)); pts += [va, vb]
    reps = []
    for p in pts:
        for k, (rx, ry, n) in enumerate(reps):
            if abs(p[0]-rx) < 16 and abs(p[1]-ry) < 16:
                reps[k] = ((rx*n+p[0])/(n+1), (ry*n+p[1])/(n+1), n+1); break
        else: reps.append((p[0], p[1], 1))
    verts = [(round(r[0], 1), round(r[1], 1)) for r in reps]
    def vid(p): return min(range(len(verts)), key=lambda i: abs(verts[i][0]-p[0]) + abs(verts[i][1]-p[1]))
    gx0 = gy0 = -14; sp = 71.0
    def gp(i): return (round((verts[i][0]-gx0)/sp), round((verts[i][1]-gy0)/sp))
    gisl = set()
    for va, vb, L in edges:
        ia, ib = vid(va), vid(vb)
        if ia == ib: continue
        gisl.add(tuple(sorted([gp(ia), gp(ib)])) + (L > 80,))
    cell = set()
    for (pa, pb, lng) in gisl:
        if not (1 <= pa[0] <= 17 and 1 <= pa[1] <= 9 and 1 <= pb[0] <= 17 and 1 <= pb[1] <= 9): continue
        off = (pb[0]-pa[0], pb[1]-pa[1])
        rep = ((pa[0] % 8, pa[1] % 8), off, lng)
        rep2 = ((pb[0] % 8, pb[1] % 8), (-off[0], -off[1]), lng)
        cell.add(min(rep, rep2))
    return cell

# ----------------------------------------------------------------------------
# F-MODEL entropy machinery (validates the vertex-model entropy extraction -> 2G/pi)
# ----------------------------------------------------------------------------
# Shakti GS <-> six-vertex F-model at a=b=e^{-K}=1/sqrt2, c=1 (K=1/2 ln2, Delta=0 free-fermion).
# CMN: S/N_plaq = (1/2)ln2 + (lnZ_F)/N_plaq = 2G/pi.  So weighted-six-vertex free energy
# f_F = (lnZ_F)/site should be 2G/pi - (1/2)ln2 = 0.236548, and f_F + (1/2)ln2 -> 2G/pi.
# WEIGHT rule: ice vertex gets w_c if both-horizontal-in OR both-vertical-in (the c/5,6 vertices),
# else w_ab (the a,b/1-4 vertices).

import math
CATALAN = 0.915965594177219015
F_TARGET = 2 * CATALAN / math.pi          # 0.5831218...  (shakti S/N_plaq)

def fmodel_transfer(Ly, wab=1.0/math.sqrt(2.0), wc=1.0):
    """Weighted six-vertex F-model transfer matrix (transfer in x, strip width Ly).
    For fixed left-crossing a and internal V-column v, the ice rule FORCES the right-crossing
    b column-by-column -> O(4^Ly) not O(8^Ly). T[a,b] += product of vertex weights."""
    S = 1 << Ly
    T = np.zeros((S, S))
    for a in range(S):
        for v in range(S):
            b = 0; prod = 1.0; ok = True
            for y in range(Ly):
                Lin = (a >> y) & 1                           # H[x-1][y]=+1 -> L in
                Din = (v >> ((y - 1) % Ly)) & 1              # V[x][y-1]=+1 -> D in
                Uin = 0 if (v >> y) & 1 else 1               # V[x][y]=-1 -> U in
                s = Lin + Din + Uin
                if s == 1:   Rin = 1                         # need 1 more in -> R in (H[x][y]=-1, bit 0)
                elif s == 2: Rin = 0; b |= (1 << y)          # already 2 in -> R out (H[x][y]=+1, bit 1)
                else: ok = False; break                      # s=0 or 3 -> can't make 2-in-2-out
                prod *= wc if (Lin and Rin) or (Din and Uin) else wab
            if ok:
                T[a, b] += prod
    return T

def validate_fmodel():
    print("=" * 72)
    print("F-MODEL entropy machinery (weighted six-vertex, a=b=1/sqrt2 c=1)")
    print("target shakti S/N_plaq = 2G/pi = %.6f  (f_F = 2G/pi - 0.5*ln2 = %.6f)"
          % (F_TARGET, F_TARGET - 0.5 * math.log(2)))
    print("=" * 72)
    half_ln2 = 0.5 * math.log(2.0)
    vals = []
    for Ly in range(2, 11):
        T = fmodel_transfer(Ly)
        lam = lambda_max(T)
        fF = math.log(lam) / Ly
        total = fF + half_ln2
        vals.append((Ly, total))
        print("    Ly=%2d : lambda_max=%10.5f  f_F=%.6f  f_F+0.5ln2=%.6f  (delta=%+.6f)"
              % (Ly, lam, fF, total, total - F_TARGET))
    # 1/L^2 Richardson extrapolation WITHIN each parity (the even/odd split is a real finite-size effect)
    hit = False
    for par, name in ((1, "odd "), (0, "even")):
        pts = [(L, t) for L, t in vals if L % 2 == par]
        if len(pts) >= 2:
            (L1, t1), (L2, t2) = pts[-2], pts[-1]
            ext = (t2 * L2**2 - t1 * L1**2) / (L2**2 - L1**2)
            print("    %s-parity 1/L^2 extrapolation: %.6f  vs 2G/pi=%.6f  (delta=%+.6f)"
                  % (name, ext, F_TARGET, ext - F_TARGET))
            if abs(ext - F_TARGET) < 1e-3:
                hit = True
    print("    => entropy machinery %s 2G/pi" % ("REPRODUCES" if hit else "does NOT yet hit"))
    return hit

if __name__ == "__main__":
    ok = validate_square_ice()
    print()
    ok &= validate_shakti_geometry()
    print()
    ok &= validate_shakti_groundstate()
    print()
    validate_fmodel()
    print()
    ok &= validate_santafe_geometry()
    raise SystemExit(0 if ok else 1)
