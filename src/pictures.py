"""The two pictures of the app, drawn from the numbers: a river that splits and a town with a building per category."""
import math
import random
from html import escape

WIDTH = 128  # the river before it splits
BOATS = 60
INK, PAPER, PALE = "#17286b", "#fffdf6", "#dfe6f7"


def bezier(a, b, c, d, n):
    for i in range(n + 1):
        t = i / n
        u = 1 - t
        yield tuple(u**3 * a[k] + 3 * u * u * t * b[k] + 3 * u * t * t * c[k] + t**3 * d[k] for k in (0, 1))


def aside(path, off):
    out = []
    for i, (x, y) in enumerate(path):
        (x0, y0), (x1, y1) = path[max(i - 1, 0)], path[min(i + 1, len(path) - 1)]
        n = math.hypot(x1 - x0, y1 - y0)
        out.append((x - (y1 - y0) / n * off, y + (x1 - x0) / n * off))
    return out


def outline(path, width):
    points = aside(path, width / 2) + aside(path, -width / 2)[::-1]
    return "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in points) + "Z"


TRUNK = [*bezier((-60, 250), (110, 330), (230, 130), (400, 200), 40), *list(bezier((400, 200), (450, 220), (490, 222), (534, 222), 14))[1:]]


def split(share):
    """The trunk and its two arms. An arm leaves from its own part of the trunk, so together they are as wide."""
    up, low = WIDTH * share, WIDTH * (1 - share)
    y_up, y_low = 222 - WIDTH / 2 + up / 2, 222 + WIDTH / 2 - low / 2
    first = [*bezier((530, y_up), (690, y_up), (720, 60), (900, 100), 40), *list(bezier((900, 100), (1010, 125), (1090, 60), (1240, 84), 30))[1:]]
    second = [*bezier((530, y_low), (680, y_low), (760, 372), (930, 336), 40), *list(bezier((930, 336), (1050, 308), (1100, 362), (1240, 336), 30))[1:]]
    return [(TRUNK, WIDTH), (first, up), (second, low)]


def spots():
    """Places for trees. They stay the same for every split, only the ones in the water disappear."""
    r, out = random.Random(8), []
    for _ in range(4000):
        x, y, size = r.uniform(5, 1195), r.uniform(34, 412), r.uniform(0.8, 1.35)
        if len(out) < 190 and all(math.hypot(x - a["x"], (y - a["y"]) * 1.3) > 25 for a in out):
            out.append({"id": len(out), "x": round(x, 1), "y": round(y, 1), "size": round(size, 2), "fir": r.random() < 0.45})
    return sorted(out, key=lambda t: t["y"])


TREES = spots()


def flow(path, width, seed):
    r, d = random.Random(seed), []
    for k in range(1, int(width // 9)):
        lane, a = aside(path, -width / 2 + k * 9), r.randint(0, 9)
        while a < len(lane) - 6:
            b = a + r.randint(6, 18)
            d.append("M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in lane[a:b]))
            a = b + r.randint(3, 9)
    return "".join(d)


def fleet(rows, path, width):
    """Rows closest to the threshold sail closest to the fork."""
    lanes = max(1, int(width // 24))
    for i, r in enumerate(rows):
        lane = aside(path, (i % lanes - (lanes - 1) / 2) * width / lanes)
        x, y = lane[min(len(lane) - 1, int(13 + (i + 0.5) / len(rows) * (len(lane) - 22)))]
        yield {**r, "x": round(x, 1), "y": round(y + 4, 1)}


def river(d, column):
    """d needs decision (automatic, check or checked) and confidence. column is what a boat is called when you point at it."""
    d = d.assign(auto=d.decision == "automatic", confidence=d.confidence.fillna(0)).sort_values("confidence", ascending=False, kind="stable")
    total, auto, done = len(d), int(d.auto.sum()), int((d.decision == "checked").sum())
    each = math.ceil(total / BOATS)
    # on a long list a boat stands for a group of equally sure tenders
    groups = [d.iloc[i:i + each] for i in range(0, total, each)]
    boats = [{"id": str(g.index[0]) if each == 1 else f"g{i}", "auto": bool(g.auto.mean() >= 0.5), "done": bool((g.decision == "checked").all()),
              "name": f"{g[column].iloc[0]} ({g.confidence.iloc[0]:.0%} sure)" if each == 1 else ""} for i, g in enumerate(groups)]
    arms = split(auto / total)
    (_, _), (first, up), (second, low) = arms
    boats = [*fleet([b for b in boats if b["auto"]][::-1], first, up), *fleet([b for b in boats if not b["auto"]], second, low)]
    wet = [(x, y, w / 2) for path, w in arms if w for x, y in path[::2]]
    shift = up / 2

    def dry(t):
        label = (45 < t["x"] < 275 and 70 < t["y"] < 172) or (935 < t["x"] < 1200 and 108 + shift < t["y"] < 300 + shift)
        return not label and all(math.hypot(t["x"] - x, t["y"] - y) > w + 14 and math.hypot(t["x"] - x, t["y"] - 24 * t["size"] - y) > w + 9 for x, y, w in wet)

    left = total - auto - done
    return {"arms": [{"water": outline(p, w), "bank": outline(p, w + 14 if w else 0), "flow": flow(p, w, i), "width": w} for i, (p, w) in enumerate(arms)],
            "trees": [{**t, "dry": dry(t)} for t in TREES], "boats": boats, "each": each,
            "tags": [{"x": 70, "y": 84, "big": total, "small": "tenders come in"},
                     {"x": 960, "y": 117 + shift, "big": auto, "small": "sorted automatically"},
                     {"x": 960, "y": 193 + shift, "big": left, "small": "still need a person" + (f", {done} checked" if done else "")}],
            "alt": f"A river of {total} tenders splits into {auto} sorted automatically and {total - auto} for a person, {done} of them checked"}


# ---------- the town ----------
SHORE, TALL = 336, 236


def roof(kind, x, w, top):
    """A roof that says what the category is about, on the same body."""
    mid = x + w / 2
    if kind == "construction":  # a tower crane
        return (f'<path d="M{x:.1f} {top - 5:.1f}h{w:.1f}v5h{-w:.1f}z"/><path d="M{mid - 3:.1f} {top - 5:.1f}v-46h6v46z"/>'
                f'<path d="M{mid - 30:.1f} {top - 50:.1f}h{w * 0.5 + 58:.1f}v4h{-w * 0.5 - 58:.1f}z"/><path d="M{mid - 30:.1f} {top - 50:.1f}h13v11h-13z"/>'
                f'<path d="M{mid:.1f} {top - 66:.1f}L{mid - 24:.1f} {top - 50:.1f}M{mid:.1f} {top - 66:.1f}L{mid + w * 0.45:.1f} {top - 50:.1f}M{mid:.1f} {top - 68:.1f}v20'
                f'M{mid + w * 0.4:.1f} {top - 46:.1f}v18" class="wire"/>')
    if kind == "medical_lab":  # a clinic with its sign on the roof
        return (f'<path d="M{x - 3:.1f} {top - 6:.1f}h{w + 6:.1f}v6h{-w - 6:.1f}z"/><path d="M{mid - 14:.1f} {top - 34:.1f}h28v28h-28z"/>'
                f'<path d="M{mid - 3:.1f} {top - 29:.1f}h6v6h6v6h-6v6h-6v-6h-6v-6h6z" class="lit"/>')
    if kind == "it_telecom":  # a mast with waves
        return (f'<path d="M{x:.1f} {top - 5:.1f}h{w:.1f}v5h{-w:.1f}z"/><path d="M{mid - 1.5:.1f} {top - 34:.1f}h3v30h-3z"/><circle cx="{mid:.1f}" cy="{top - 36:.1f}" r="3.5"/>'
                f'<path d="M{mid + 8:.1f} {top - 44:.1f}a11 11 0 0 1 0 16M{mid - 8:.1f} {top - 44:.1f}a11 11 0 0 0 0 16M{mid + 14:.1f} {top - 50:.1f}a19 19 0 0 1 0 28M{mid - 14:.1f} {top - 50:.1f}a19 19 0 0 0 0 28" class="wire"/>')
    if kind == "admin_training":  # a school with a bell tower
        return (f'<path d="M{x - 4:.1f} {top:.1f}l{w * 0.26:.1f} -15h{w * 0.48 + 8:.1f}l{w * 0.26:.1f} 15z"/><path d="M{mid - 8:.1f} {top - 15:.1f}v-13h16v13z"/>'
                f'<path d="M{mid - 12:.1f} {top - 28:.1f}l12 -13 12 13z"/>')
    if kind == "transport":  # a station hall
        return f'<path d="M{x - 3:.1f} {top:.1f}a{w / 2 + 3:.1f} 24 0 0 1 {w + 6:.1f} 0z"/>'
    if kind == "misc":  # a warehouse
        return "".join(f'<path d="M{x + w * j / 3:.1f} {top:.1f}v-15l{w / 3:.1f} 15z"/>' for j in range(3))
    if kind == "facilities":  # a block with a water tank
        return (f'<path d="M{x - 3:.1f} {top - 6:.1f}h{w + 6:.1f}v6h{-w - 6:.1f}z"/><path d="M{x + w * 0.58:.1f} {top - 25:.1f}h{w * 0.27:.1f}v15h{-w * 0.27:.1f}z"/>'
                f'<path d="M{x + w * 0.62:.1f} {top - 11:.1f}v6M{x + w * 0.81:.1f} {top - 11:.1f}v6" class="wire"/>')
    return f'<path d="M{x - 4:.1f} {top:.1f}l{w / 2 + 4:.1f} -20 {w / 2 + 4:.1f} 20z"/>'  # an office with a pediment


def city(g, unit):
    """g holds category, name, amount, sure and text, one row per building from left to right."""
    r, top = random.Random(2), max(g.amount.max(), 1e-9)
    total, sure = g.amount.sum(), g.sure.sum()
    out, tags, slot = [], [], 1160 / len(g)
    for cx, cy, wide in ((170, 40, 170), (400, 88, 110), (900, 34, 150), (1090, 84, 100)):
        for k in range(11):
            half, off = wide * math.sin(math.pi * (k + 1) / 12) ** 0.6 * r.uniform(0.45, 1), r.uniform(-30, 30)
            out.append(f'<path class="sky" d="M{cx + off - half:.0f} {cy + k * 4}H{cx + off + half:.0f}" stroke-width="{0.7 + 0.07 * k:.2f}"/>')
    hill = " L".join(f"{x},{SHORE - 26 - 30 * math.sin(math.pi * x / 1200) - 7 * math.sin(x / 50):.1f}" for x in range(0, 1201, 20))
    out.append(f'<path class="hill" d="M0,{SHORE} L{hill} L1200,{SHORE}Z"/>')
    for i, b in enumerate(g.itertuples()):
        tags.append(f'<li style="left:{(20 + slot * (i + 0.5)) / 12:.2f}%"><b>{escape(b.text)}</b>{escape(b.name)}</li>')
        if not b.amount:
            continue
        w = min(104, slot * 0.7)
        x, h = 20 + slot * (i + 0.5) - w / 2, TALL * b.amount / top
        solid = h * b.sure / b.amount
        y, line = SHORE - h, SHORE - solid
        out.append(f'<g class="house"><title>{escape(b.name)}: {escape(b.text)}</title><g class="roof">{roof(b.category, x, w, y)}</g>'
                   f'<rect class="wall" x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.2f}"/>')
        shade = "".join(f"M{x + w * r.uniform(0.74, 0.8):.1f} {v}H{x + w:.1f}" for v in range(int(y) + 4, int(line), 4))
        out.append(f'<path class="shade" d="{shade}"/><rect class="solid" x="{x:.1f}" y="{line:.1f}" width="{w:.1f}" height="{solid:.2f}"/>')
        for row in range(int((h - 12) // 21)):
            wy = y + 10 + row * 21
            if wy < line < wy + 12:  # no window on the edge between open and solid
                continue
            panes = "".join(f"M{x + w * (0.1 + 0.21 * c):.1f} {wy + 12:.1f}v-8a{w * 0.055:.1f} 4 0 0 1 {w * 0.11:.1f} 0v8z" for c in range(3))
            out.append(f'<path class="{"lit" if wy >= line else "pane"}" d="{panes}"/>')
        out.append(f'<path class="roof" d="M{x - 5:.1f} {SHORE - 3}h{w + 10:.1f}v3h{-w - 10:.1f}z"/></g>')
    for i in range(len(g) + 1):
        for dx in (-9, 6):
            x, h = 20 + slot * i + dx, r.uniform(26, 56)
            out.append(f'<path class="roof" d="M{x:.1f} {SHORE}c-9 -{h * 0.4:.1f} -4 -{h * 0.8:.1f} 0 -{h:.1f}c4 {h * 0.2:.1f} 9 {h * 0.6:.1f} 0 {h:.1f}z"/>')
    for k in range(9):
        x, d = -20 + r.uniform(0, 30), ""
        while x < 1200:
            e = x + r.uniform(18, 95)
            d += f"M{x:.0f} {SHORE + 5 + k * 3.4:.1f}H{e:.0f}"
            x = e + r.uniform(5, 14 + k * 5)
        out.append(f'<path class="{"sea" if k < 3 else "far"}" d="{d}"/>')
    share = f"{sure / total:.0%}" if total else "0%"
    alt = f"One building per category, as tall as its {'number of tenders' if unit == 'tenders' else 'estimated value'}. {share} of the total has a certain category"
    return f'<svg viewBox="0 0 1200 370" role="img" aria-label="{escape(alt)}">{"".join(out)}</svg><ul>{"".join(tags)}</ul>'


def bars(g):
    """name, amount, sure and text per row: a bar for the total, filled as far as the category is certain."""
    top = max(g.amount.max(), 1e-9)
    return "<ol>" + "".join(f'<li><span>{escape(str(r.name_))}</span><i><u style="width:{100 * r.sure / top:.1f}%"></u><s style="width:{100 * r.amount / top:.1f}%"></s></i>'
                            f"<b>{escape(r.text)}</b></li>" for r in g.rename(columns={"name": "name_"}).itertuples()) + "</ol>"
