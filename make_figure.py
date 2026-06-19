#!/usr/bin/env python3
"""Generate Fig.1: a patch of the Santa Fe lattice, from our own santafe_lattice() coordinates
(not MNN's figure). Short islands thin/grey, long islands thick/colored, z4 vertices marked,
one 8x8 unit cell outlined."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import spinice_lab as S

W, H, isl = S.santafe_lattice(2, 2)          # 16x16 grid = 4 unit cells
inc = S.lattice_incidence(W, H, isl)
occ = [v for v in inc]
z4 = [v for v in occ if len(inc[v]) == 4]

fig, ax = plt.subplots(figsize=(6.2, 6.2))
for a, b in isl:
    # draw only islands that don't wrap the torus boundary (for a clean open patch)
    if abs(a[0] - b[0]) > 2 or abs(a[1] - b[1]) > 2:
        continue
    long = (abs(a[0] - b[0]) + abs(a[1] - b[1])) == 2
    ax.plot([a[0], b[0]], [a[1], b[1]],
            color=("#c1272d" if long else "#888888"),
            lw=(3.0 if long else 1.2), solid_capstyle="round", zorder=2 if long else 1)
# z4 vertices
ax.scatter([v[0] for v in z4], [v[1] for v in z4], s=42, c="#1f3b73", zorder=3)
# z3 vertices (small)
z3 = [v for v in occ if len(inc[v]) == 3]
ax.scatter([v[0] for v in z3], [v[1] for v in z3], s=7, c="#444444", zorder=3)
# outline one 8x8 unit cell
ax.add_patch(Rectangle((1, 1), 8, 8, fill=False, ls="--", ec="#1f3b73", lw=1.3, zorder=4))

ax.set_xlim(0.0, 13.5); ax.set_ylim(0.0, 13.5)
ax.set_aspect("equal"); ax.axis("off")
# legend
ax.plot([], [], color="#888888", lw=1.2, label="short island")
ax.plot([], [], color="#c1272d", lw=3.0, label="long island")
ax.scatter([], [], s=42, c="#1f3b73", label="coordination 4")
ax.legend(loc="upper right", frameon=False, fontsize=9)
plt.tight_layout()
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "santafe_lattice.pdf")
plt.savefig(out, bbox_inches="tight"); plt.savefig(out[:-4] + ".png", dpi=150, bbox_inches="tight")
print("wrote", out)
