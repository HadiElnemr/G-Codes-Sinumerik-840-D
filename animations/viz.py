"""Render the Sinumerik programs of this repo as short GIFs.

Usage: python viz.py REPO_DIR OUT_DIR     (needs numpy, matplotlib, pillow)

shortcut: understands only what these programs use (G0-G3 with CR=, G90/G91,
G41/G40, CYCLE95 longitudinal roughing); extend parse() for anything else.
"""
import re
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

# Stock size X, Y in mm, read off the workpiece screenshots: the G-code does not carry it.
MILL = {
    "assignment1/1_I.MPF": (50, 80),
    "assignment2/2.MPF": (100, 90),
    "assignment3/3.MPF": (154, 128),
    "Milling Project/MILL_PROJECT.MPF": (328, 253),
}
TURN = ["assignment4/4_G.MPF", "Turning Project/MAIN.MPF"]
TOP = 2.0  # raw stock surface above Z0 (same in all four screenshots)
RES = 0.5  # mm per height-map cell
FRAMES = 90


def arc(p, q, r, ccw, step=0.5):
    """Points on the arc p -> q with radius r (negative r = more than 180 degrees)."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    d = q - p
    L = np.hypot(*d)
    h = np.sqrt(max(r * r - L * L / 4, 0))
    left = np.array([-d[1], d[0]]) / L
    c = (p + q) / 2 + left * h * (1 if ccw else -1) * np.sign(r)
    a0, a1 = np.arctan2(*(p - c)[::-1]), np.arctan2(*(q - c)[::-1])
    if ccw and a1 <= a0:
        a1 += 2 * np.pi
    if not ccw and a1 >= a0:
        a1 -= 2 * np.pi
    a = np.linspace(a0, a1, max(2, int(abs(a1 - a0) * abs(r) / step) + 1))
    return c + abs(r) * np.c_[np.cos(a), np.sin(a)]


def parse(path, turning=False):
    """-> (moves, cycles). A move is a dict with pts[N,3] as X,Y,Z; X is a radius when turning."""
    pos = dict(X=0.0, Y=0.0, Z=50.0)
    g, inc, comp, tool, diam = 0, False, False, "", 0.0
    ia, ib = (2, 0) if turning else (0, 1)  # arc plane: ZX or XY
    moves, cycles = [], []
    for line in Path(path).read_text().splitlines():
        code, _, comment = line.partition(";")
        m = re.search(r'CYCLE95\("(\w+)",([\d.]+)', code)
        if m:
            cycles.append((m[1], float(m[2])))
            continue
        words = re.findall(r"([A-Z]+)=?(-?\d*\.?\d+)", re.sub(r"^\s*N\d+", "", code))
        gs = [int(float(v)) for k, v in words if k == "G"]
        inc = True if 91 in gs else False if 90 in gs else inc
        comp = True if 41 in gs else False if 40 in gs else comp
        g = next((x for x in gs if x < 4), g)
        if any(k == "T" for k, _ in words):
            tool = comment.strip()
            d = re.search(r"D(\d+)", comment)
            diam = float(d[1]) if d else 0.0
        new = dict(pos)
        for k, v in words:
            if k in pos:
                v = float(v) / (2 if turning and k == "X" else 1)
                new[k] = pos[k] + v if inc else v
        if new == pos:
            continue
        p0, p1 = (np.array([s[k] for k in "XYZ"]) for s in (pos, new))
        cr = next((float(v) for k, v in words if k == "CR"), None)
        if g in (2, 3) and cr:
            ab = arc(p0[[ia, ib]], p1[[ia, ib]], cr, g == 3)
            pts = np.tile(p0, (len(ab), 1))
            pts[:, ia], pts[:, ib] = ab[:, 0], ab[:, 1]
        else:
            pts = np.linspace(p0, p1, max(2, int(np.linalg.norm(p1 - p0)) + 1))
        moves.append(dict(g=g, pts=pts, tool=tool, r=diam / 2, comp=comp))
        pos = new
    return moves, cycles


def compensate(moves):
    """Apply G41: shift compensated blocks left by the tool radius, round outside corners."""
    end = t_end = None  # tool-centre XY and direction at the end of the previous block
    for i, m in enumerate(moves):
        P = m["pts"]
        xy = P[:, :2]
        if m["comp"] and i and moves[i - 1]["comp"] and np.ptp(xy, axis=0).any():
            t = np.gradient(xy, axis=0)
            t /= np.hypot(*t.T)[:, None]
            off = xy + m["r"] * np.c_[-t[:, 1], t[:, 0]]
            z = P[:, 2]
            if t_end is None:  # previous block is the approach: aim it at our offset start
                q = moves[i - 1]["pts"]
                q[:, :2] = np.linspace(q[0, :2], off[0], len(q))
            elif np.hypot(*(off[0] - end)) > 1e-6:
                right_turn = t_end[0] * t[0, 1] - t_end[1] * t[0, 0] < 0
                join = arc(end, off[0], m["r"], False) if right_turn else np.linspace(end, off[0], 5)
                off = np.r_[join, off]
                z = np.r_[np.full(len(join), z[0]), z]
            m["pts"] = np.c_[off, z]
            end, t_end = off[-1], t[-1]
        else:
            if t_end is not None:  # leaving compensation: start from where the tool really is
                xy[:] = np.linspace(end, xy[-1].copy(), len(xy))
            end, t_end = xy[-1], None


def stamp(Z, x, y, z, r):
    """Lower the height map to z under a flat-bottomed tool of radius r at x, y."""
    j0, j1 = max(int((x - r) / RES), 0), min(int((x + r) / RES) + 1, Z.shape[1])
    i0, i1 = max(int((y - r) / RES), 0), min(int((y + r) / RES) + 1, Z.shape[0])
    if j0 >= j1 or i0 >= i1:
        return
    yy, xx = np.ogrid[i0:i1, j0:j1]
    hit = ((xx + 0.5) * RES - x) ** 2 + ((yy + 0.5) * RES - y) ** 2 <= r * r
    sub = Z[i0:i1, j0:j1]
    sub[hit] = np.minimum(sub[hit], z)


def save(fig, update, n, out):
    frames = list(range(n)) + [n - 1] * 25  # hold the finished part
    FuncAnimation(fig, update, frames=frames).save(out, writer=PillowWriter(fps=15), dpi=80)
    plt.close(fig)
    print("wrote", out)


def mill(path, size, out):
    moves, _ = parse(path)
    compensate(moves)
    pts = np.concatenate([m["pts"] for m in moves])
    owner = np.concatenate([[i] * len(m["pts"]) for i, m in enumerate(moves)])
    W, H = size
    Z = np.full((int(H / RES), int(W / RES)), TOP)
    pad = 30
    fig, ax = plt.subplots(figsize=(7, 7 * (H + 2 * pad) / (W + 2 * pad) + 0.8))
    im = ax.imshow(Z, origin="lower", extent=(0, W, 0, H), cmap="viridis", vmin=pts[:, 2].min(), vmax=TOP)
    fig.colorbar(im, ax=ax, label="Z [mm]", shrink=0.8)
    cutter = plt.Circle((0, 0), 1, fill=False, color="red", lw=1.5)
    ax.add_patch(cutter)
    ax.set(xlim=(-pad, W + pad), ylim=(-pad, H + pad), aspect="equal", xlabel="X [mm]", ylabel="Y [mm]")
    done = [0]

    def update(f):
        stop = (f + 1) * len(pts) // FRAMES
        for k in range(done[0], stop):
            x, y, z = pts[k]
            if z < TOP:
                stamp(Z, x, y, z, moves[owner[k]]["r"])
        done[0] = max(done[0], stop)
        m = moves[owner[stop - 1]]
        im.set_data(Z)
        cutter.center, cutter.radius = pts[stop - 1, :2], m["r"]
        ax.set_title(f"{Path(path).name}  |  {m['tool']}")

    save(fig, update, FRAMES, out)


def turn(path, out):
    path = Path(path)
    moves, cycles = parse(path, turning=True)
    sub, mid = cycles[0]  # contour subprogram and roughing depth per pass
    contour = np.concatenate([m["pts"] for m in parse(path.with_name(sub + ".MPF"), True)[0][1:]])
    cz, cr = contour[::-1, 2], contour[::-1, 0]
    R0 = next(m["pts"][0, 0] for m in moves if m["g"] == 1)  # the facing cut starts on the stock surface
    zz = np.linspace(cz.min() - 20, 0, 800)
    target = np.interp(zz, cz, cr, left=R0)
    levels = np.arange(R0, target.min() - mid, -mid)
    n_fin = 25
    fig, ax = plt.subplots(figsize=(7, 4.5))

    def update(f):
        ax.clear()
        if f < len(levels):
            prof = np.maximum(target, levels[f])
            cut = zz[target < levels[f]]
            tip = (cut.min() if len(cut) else 0, levels[f])
            phase = f"CYCLE95 roughing, {mid:g} mm per pass"
        else:
            prof = target
            k = min((f - len(levels) + 1) * len(contour) // n_fin, len(contour)) - 1
            tip = (contour[k, 2], contour[k, 0])
            phase = "CYCLE95 finishing"
        ax.fill_between(zz, -prof, prof, color="0.6")
        ax.plot(zz, target, "k--", lw=0.8)
        ax.plot(zz, -target, "k--", lw=0.8)
        ax.axhline(0, color="k", lw=0.5, ls="-.")
        ax.plot(*tip, "rv", ms=10)
        ax.set(xlim=(zz[0], 10), ylim=(-R0 - 8, R0 + 12), aspect="equal", xlabel="Z [mm]", ylabel="radius [mm]")
        ax.set_title(f"{path.name}  |  {phase}")

    save(fig, update, len(levels) + n_fin, out)


if __name__ == "__main__":
    a = arc((1, 0), (0, 1), 1, True)  # quarter of the unit circle
    assert np.allclose(a[[0, -1]], [(1, 0), (0, 1)]) and np.allclose(np.hypot(*a.T), 1)
    repo, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for rel, size in MILL.items():
        mill(repo / rel, size, out / (Path(rel).stem + ".gif"))
    for rel in TURN:
        turn(repo / rel, out / (Path(rel).stem + ".gif"))
