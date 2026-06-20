#!/usr/bin/env python3
"""Independent verification of Pro's brief-#2 multiplicity enumeration (internal=4, external=12).
We replicate the cut-patch boundary Pro specified, brute-enumerate the GS-compatible configs of the
patch (z4=Type I, z3=Type A/B), and confirm the minimum-defect count is exactly 4 (internal) and 12
(external) -- and that the 3-Type-B configs match Pro's listed routes. Built on the raw island
lattice; uses none of the eight-vertex structure."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from collections import Counter, defaultdict
import spinice_lab as S

DIR = {'L': (-1, 0), 'R': (1, 0), 'U': (0, 1), 'D': (0, -1)}

W, H, ISL = S.santafe_lattice(3, 2)            # 24x16 torus; patches [1,9]x[1,5] are interior
INC = S.lattice_incidence(W, H, ISL)
occ = set(INC.keys())


def dir_of(v, o):
    di = ((o[0]-v[0]+W//2) % W)-W//2; dj = ((o[1]-v[1]+H//2) % H)-H//2
    return 'R' if di > 0 and abs(di) >= abs(dj) else 'L' if di < 0 and abs(di) >= abs(dj) else 'U' if dj > 0 else 'D'


def leg_island(v, d):
    """island index of v's leg in direction d (short or long), or None."""
    for k in INC[v]:
        a, b = ISL[k]; o = b if a == v else a
        if dir_of(v, o) == d:
            return k
    return None


def set_bit_for_state(k, v, state):
    """spin bit so that vertex v sees 'I' (in) or 'O' (out) on island k=(a,b).
    in at v: bit==1 if v==b else bit==0."""
    a, b = ISL[k]
    if v == b:
        return 1 if state == 'I' else 0
    else:
        return 0 if state == 'I' else 1


def verify_patch(name, Vpatch, boundary, expect, pro_routes):
    """boundary: list of (vertex, direction, state). Enumerate GS-compatible configs of the patch
    with those cut islands fixed; tally by #TypeB; check min-#B count == expect and routes match."""
    Vset = set(Vpatch)
    # classify islands incident to the patch
    internal, cut = set(), {}
    for v in Vpatch:
        for k in INC[v]:
            a, b = ISL[k]; o = b if a == v else a
            if o in Vset:
                internal.add(k)
            else:
                cut.setdefault(k, v)        # cut island, inside endpoint v
    # fix cut bits from the boundary spec; verify coverage
    fixed = {}
    spec_islands = set()
    for (v, d, st) in boundary:
        k = leg_island(v, d)
        assert k is not None, f"{name}: no leg {d} at {v}"
        assert k in cut, f"{name}: leg {d} at {v} (island {k}={ISL[k]}) is not a cut island"
        fixed[k] = set_bit_for_state(k, v, st); spec_islands.add(k)
    missing = set(cut) - spec_islands
    extra = spec_islands - set(cut)
    print(f"[{name}] patch: {len(Vpatch)} vertices, {len(internal)} internal islands, {len(cut)} cut islands")
    print(f"        boundary spec covers cut islands exactly: {not missing and not extra}"
          + (f"  MISSING {[ISL[k] for k in missing]}" if missing else "")
          + (f"  EXTRA {extra}" if extra else ""))
    # precompute per-vertex GS-compatible local-config tables
    occ_e, vlegs, vtable, vttype, _ = S.lattice_energy_tables(W, H, ISL)
    verts = sorted(Vpatch)
    allowed = {}
    for v in verts:
        z = len(vlegs[v])
        allowed[v] = [(loc, 1 if vttype[v][loc] == 'B' else 0) for loc in range(1 << z)
                      if (z == 4 and vttype[v][loc] == 'I') or (z == 3 and vttype[v][loc] in ('A', 'B'))]
    bit = dict(fixed)            # start with cut islands fixed
    nB_hist = Counter()
    bsets_by_nB = defaultdict(list)

    def rec(vi, nB, bset):
        if vi == len(verts):
            nB_hist[nB] += 1
            bsets_by_nB[nB].append(frozenset(bset))
            return
        v = verts[vi]; legs = vlegs[v]
        for loc, nb in allowed[v]:
            ok = True
            for p, k in enumerate(legs):
                if k in bit and ((loc >> p) & 1) != bit[k]:
                    ok = False; break
            if not ok:
                continue
            setk = []
            for p, k in enumerate(legs):
                if k not in bit:
                    bit[k] = (loc >> p) & 1; setk.append(k)
            rec(vi + 1, nB + nb, bset + [v] if nb else bset)
            for k in setk:
                del bit[k]
    rec(0, 0, [])
    minB = min(nB_hist) if nB_hist else None
    print(f"        #TypeB histogram over GS-compatible patch configs: {dict(sorted(nB_hist.items()))}")
    cnt = nB_hist.get(minB, 0)
    print(f"        minimum #TypeB = {minB}; multiplicity (count at min) = {cnt}  "
          f"(Pro: {expect})  -> {'MATCH' if cnt == expect else '*** MISMATCH ***'}")
    # cross-check the min-B Type-B vertex sets against Pro's routes
    mine = set(bsets_by_nB[minB])
    pro = set(frozenset(r) for r in pro_routes)
    print(f"        Type-B vertex sets match Pro's listed routes: {mine == pro}"
          + ("" if mine == pro else f"\n          mine-not-pro: {sorted(map(sorted,mine-pro))}\n          pro-not-mine: {sorted(map(sorted,pro-mine))}"))
    return cnt == expect and mine == pro


if __name__ == "__main__":
    print("=" * 72)
    print("Geometry checks (Pro's plaquette P and rectangles)")
    print("=" * 72)
    for c in [(1, 1), (5, 1), (5, 5), (1, 5)]:
        print(f"  corner {c}: coordination {len(INC[c])} (expect 4)  -> {'z4' if len(INC[c])==4 else 'NOT z4'}")
    print(f"  fused (3,3) occupied? {(3,3) in occ} (expect False)")
    lh = leg_island((2, 3), 'R')
    print(f"  long-H island at (2,3) R-leg: {ISL[lh]} sep={S._min_image_sep(*ISL[lh],W,H)} (expect (2,3)-(4,3), sep 2)")

    print("\n" + "=" * 72)
    print("INTERNAL pairing -- expect multiplicity 4")
    print("=" * 72)
    Vint = [(i, j) for i in range(1, 6) for j in range(1, 6) if (i, j) != (3, 3)]
    bnd_int = ([((1, 1), 'L', 'I'), ((1, 3), 'L', 'I'), ((1, 5), 'L', 'I')]
               + [((5, 1), 'R', 'I'), ((5, 3), 'R', 'I'), ((5, 5), 'R', 'I')]
               + [((1, 1), 'D', 'O'), ((2, 1), 'D', 'I'), ((4, 1), 'D', 'I'), ((5, 1), 'D', 'O')]
               + [((1, 5), 'U', 'O'), ((2, 5), 'U', 'I'), ((4, 5), 'U', 'I'), ((5, 5), 'U', 'O')])
    pro_int = [{(3, 2), (2, 2), (2, 3)}, {(3, 2), (4, 2), (4, 3)},
               {(2, 3), (2, 4), (3, 4)}, {(4, 3), (4, 4), (3, 4)}]
    ok_int = verify_patch("internal", Vint, bnd_int, 4, pro_int)

    print("\n" + "=" * 72)
    print("EXTERNAL east pairing -- expect multiplicity 12")
    print("=" * 72)
    Vext = [(2, 2), (2, 3), (3, 1), (3, 2), (4, 1), (4, 2), (4, 3), (4, 4),
            (5, 1), (5, 2), (5, 3), (5, 4), (5, 5), (6, 1), (6, 2), (6, 3), (6, 4), (6, 5), (7, 2), (7, 4)]
    bnd_ext = [((2, 2), 'L', 'I'), ((2, 3), 'U', 'I'), ((3, 1), 'L', 'I'), ((4, 1), 'D', 'I'),
               ((4, 4), 'L', 'O'), ((5, 1), 'D', 'O'), ((5, 5), 'L', 'O'), ((5, 5), 'U', 'I'),
               ((6, 1), 'R', 'O'), ((6, 5), 'R', 'I'), ((7, 2), 'R', 'O'), ((7, 4), 'R', 'I')]
    pro_ext = [{(3, 2), (5, 2), (6, 2)}, {(3, 2), (5, 2), (6, 3)}, {(4, 2), (5, 2), (6, 2)}, {(4, 2), (5, 2), (6, 3)},
               {(4, 3), (5, 2), (6, 2)}, {(4, 3), (5, 2), (6, 3)}, {(4, 3), (5, 3), (6, 2)}, {(4, 3), (5, 3), (6, 3)},
               {(4, 3), (5, 3), (6, 3)}, {(4, 3), (5, 3), (6, 4)}, {(4, 3), (5, 4), (6, 3)}, {(4, 3), (5, 4), (6, 4)}]
    ok_ext = verify_patch("external", Vext, bnd_ext, 12, pro_ext)

    print("\nRESULT:", "BOTH MULTIPLICITIES VERIFIED" if (ok_int and ok_ext) else "DISCREPANCY -- see above")
