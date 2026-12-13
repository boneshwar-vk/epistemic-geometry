"""viz: the two Plan-1 reductions, with matplotlib OPTIONAL and a text/ASCII fallback.

- ``forest_plot(delta_ell_table)`` -- the money figure: the derived Delta-ell per
  (truth, score, model, category) as a forest plot (point estimate + CI, a zero reference line,
  and the CROSS-MODEL sign made explicit). A negative Delta-ell means the truth coordinate peaks
  SHALLOWER than the model's self-confidence.
- ``heatmap(atlas_table)`` -- per-layer decodability across (model x target x category), in
  fractional depth, the exploratory localization heatmap.

matplotlib is an OPTIONAL dependency (the ``viz`` extra). If it is absent, these functions NEVER
hard-fail: they return a :class:`Figure` carrying the plot DATA (a plain dict) and an ASCII text
rendering, and ``Figure.save`` writes a ``.txt`` instead of a ``.png``. If matplotlib is present,
``Figure.mpl`` is a real Figure and ``save`` writes an image.

Pure-python/pandas front-end; no numpy-heavy work. Accepts a pandas DataFrame or a list of dicts.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

__all__ = ["forest_plot", "heatmap", "Figure", "HAS_MPL"]


def _is_num(x) -> bool:
    """True for a finite real number (NaN / None / non-numeric -> False)."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _try_mpl():
    try:
        import matplotlib
        matplotlib.use("Agg")  # headless; safe in CI
        import matplotlib.pyplot as plt
        return plt
    except Exception:
        return None


HAS_MPL = _try_mpl() is not None


@dataclass
class Figure:
    """A rendered reduction: the plot ``data`` (always), a ``text`` fallback (always), and an
    optional matplotlib ``mpl`` figure. ``save`` writes a .png when matplotlib is present else a
    .txt -- it never raises for want of a plotting backend.
    """

    kind: str
    data: dict
    text: str
    mpl: object = None
    _meta: dict = field(default_factory=dict)

    def save(self, path: str) -> str:
        if self.mpl is not None:
            if not path.lower().endswith((".png", ".pdf", ".svg")):
                path = path + ".png"
            self.mpl.savefig(path, bbox_inches="tight", dpi=120)
            return path
        if not path.lower().endswith(".txt"):
            path = (path.rsplit(".", 1)[0] if "." in path.rsplit("/", 1)[-1] else path) + ".txt"
        with open(path, "w") as f:
            f.write(self.text)
        return path

    def __str__(self) -> str:
        return self.text


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _rows(table):
    """Accept a DataFrame or a list of dicts; return a list of dicts."""
    if table is None:
        return []
    if hasattr(table, "to_dict"):
        return table.to_dict("records")
    return list(table)


def _fmt(x, nd=3):
    try:
        if x is None:
            return "  n/a"
        return f"{float(x):+.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


# --------------------------------------------------------------------------- #
# forest plot (the money figure)
# --------------------------------------------------------------------------- #
def forest_plot(delta_ell_table, *, title: str = "Delta-ell (truth vs model confidence)",
                width: int = 41) -> Figure:
    """Forest plot of Delta-ell with CIs and the cross-model sign. Delta-ell < 0 == truth shallower
    than the model's confidence. ``delta_ell_table`` is the sweep's ``delta_ell`` DataFrame (or a
    list of dicts with ``truth, score, model, category, delta_ell, ci_lo, ci_hi``).
    """
    rows = _rows(delta_ell_table)
    labels, ests, los, his = [], [], [], []
    for r in rows:
        lab = f"{r.get('truth','?')} vs {r.get('score','?')} [{r.get('model','?')}/{r.get('category','all')}]"
        labels.append(lab)
        ests.append(r.get("delta_ell"))
        los.append(r.get("ci_lo"))
        his.append(r.get("ci_hi"))
    data = {"labels": labels, "delta_ell": ests, "ci_lo": los, "ci_hi": his, "title": title}

    # value range for the ASCII axis (include 0)
    vals = [v for v in (ests + los + his) if _is_num(v)]
    lo = min(vals + [0.0]) if vals else -1.0
    hi = max(vals + [0.0]) if vals else 1.0
    if hi - lo < 1e-9:
        lo, hi = lo - 1.0, hi + 1.0
    span = hi - lo

    def col(x):
        return int(round((x - lo) / span * (width - 1)))

    zero_col = col(0.0)
    lines = [f"FOREST PLOT -- {title}", f"axis: [{lo:+.3f} .. {hi:+.3f}]  (| = 0)", ""]
    if not rows:
        lines.append("  (no Delta-ell cells)")
    for r, lab, e, l, h in zip(rows, labels, ests, los, his):
        bar = [" "] * width
        bar[max(0, min(width - 1, zero_col))] = "|"
        if _is_num(l) and _is_num(h):
            a, b = sorted((col(l), col(h)))
            for c in range(max(0, a), min(width, b + 1)):
                if bar[c] == " ":
                    bar[c] = "-"
        if _is_num(e):
            c = max(0, min(width - 1, col(e)))
            bar[c] = "*"
        flag = ""
        if r.get("underpowered"):
            flag += " [underpowered]"
        elif r.get("significant"):
            flag += " [sig]"
        sign = r.get("sign")
        sgn = "neg" if (sign == -1 or (_is_num(e) and e < 0)) else (
            "pos" if (sign == 1 or (_is_num(e) and e > 0)) else "0")
        lines.append(f"  {''.join(bar)}  {_fmt(e)} ({sgn}){flag}  {lab}")
    text = "\n".join(lines)

    plt = _try_mpl()
    fig = None
    if plt is not None and rows:
        fig, ax = plt.subplots(figsize=(7, 0.5 * len(rows) + 1.5))
        ys = list(range(len(rows)))
        for y, e, l, h in zip(ys, ests, los, his):
            if _is_num(e):
                if _is_num(l) and _is_num(h):
                    ax.plot([l, h], [y, y], color="#555", lw=1.5, zorder=1)
                ax.scatter([e], [y], color=("#c23" if e < 0 else "#27a"), zorder=2)
        ax.axvline(0.0, color="k", lw=0.8, ls="--")
        ax.set_yticks(ys)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel("Delta-ell  (fractional depth; <0 = truth shallower than confidence)")
        ax.set_title(title)
        ax.invert_yaxis()
        fig.tight_layout()
    return Figure(kind="forest", data=data, text=text, mpl=fig)


# --------------------------------------------------------------------------- #
# heatmap (per-layer decodability)
# --------------------------------------------------------------------------- #
def heatmap(atlas_table, *, value: str = "score",
            title: str = "Per-layer decodability atlas") -> Figure:
    """Decodability heatmap: rows = (model x target x category), columns = fractional depth.

    ``atlas_table`` is the sweep's long-form ``atlas`` DataFrame (or dicts). Values are averaged
    across seeds per (row, layer). A greyed cell renders as '.' in the ASCII fallback.
    """
    rows = _rows(atlas_table)
    # group: (model, target_key, category) -> {frac_depth: [scores], greyed}. Key on target_key
    # (provenance), so the same score name from two producers (plddt@esm3 vs plddt@boltz2) is not
    # averaged into one row -- matches the provenance-keyed BH family (sweep._aggregate_and_bh).
    grid: dict = {}
    fracs: set = set()
    for r in rows:
        krow = (r.get("model"), r.get("target_key") or r.get("target"), r.get("category", "all"))
        fd = r.get("frac_depth", 0.0)
        try:
            fd = round(float(fd), 3)
        except (TypeError, ValueError):
            fd = 0.0
        fracs.add(fd)
        cell = grid.setdefault(krow, {})
        agg = cell.setdefault(fd, {"vals": [], "greyed": []})
        v = r.get(value)
        if _is_num(v):
            agg["vals"].append(float(v))
        agg["greyed"].append(bool(r.get("greyed")))

    frac_cols = sorted(fracs)
    row_keys = list(grid.keys())
    matrix = []
    for krow in row_keys:
        line = []
        for fd in frac_cols:
            agg = grid[krow].get(fd)
            if agg and agg["vals"]:
                line.append(sum(agg["vals"]) / len(agg["vals"]))
            else:
                line.append(None)
        matrix.append(line)
    data = {"rows": [list(k) for k in row_keys], "frac_depth": frac_cols,
            "matrix": matrix, "value": value, "title": title}

    # ASCII ramp
    ramp = " .:-=+*#%@"
    flat = [v for line in matrix for v in line if _is_num(v)]
    vmin = min(flat) if flat else 0.0
    vmax = max(flat) if flat else 1.0
    rng = (vmax - vmin) or 1.0

    def glyph(v, greyed):
        if not _is_num(v):
            return " "
        if greyed:
            return "."
        return ramp[max(0, min(len(ramp) - 1, int((v - vmin) / rng * (len(ramp) - 1))))]

    header = "fd: " + " ".join(f"{f:0.2f}" for f in frac_cols)
    lines = [f"HEATMAP -- {title} (value={value}; ramp '{ramp}', '.'=greyed)",
             f"range [{vmin:+.3f}..{vmax:+.3f}]", "    " + header]
    if not rows:
        lines.append("  (no atlas cells)")
    for krow, line in zip(row_keys, matrix):
        # greyed flag per cell: majority greyed
        cells = []
        for fd, v in zip(frac_cols, line):
            agg = grid[krow].get(fd)
            g = bool(agg and sum(agg["greyed"]) > len(agg["greyed"]) / 2) if agg else False
            cells.append(glyph(v, g))
        lines.append(f"  [{'|'.join(str(x) for x in krow)}]  {''.join(cells)}")
    text = "\n".join(lines)

    plt = _try_mpl()
    fig = None
    if plt is not None and row_keys and frac_cols:
        import numpy as np
        arr = np.array([[ (v if isinstance(v, (int, float)) else np.nan) for v in line]
                        for line in matrix], dtype=float)
        fig, ax = plt.subplots(figsize=(1.0 + 0.6 * len(frac_cols), 0.5 * len(row_keys) + 1.5))
        im = ax.imshow(arr, aspect="auto", cmap="viridis")
        ax.set_xticks(range(len(frac_cols)))
        ax.set_xticklabels([f"{f:0.2f}" for f in frac_cols], rotation=45, fontsize=7)
        ax.set_yticks(range(len(row_keys)))
        ax.set_yticklabels(["/".join(str(x) for x in k) for k in row_keys], fontsize=7)
        ax.set_xlabel("fractional depth")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, label=value)
        fig.tight_layout()
    return Figure(kind="heatmap", data=data, text=text, mpl=fig)
