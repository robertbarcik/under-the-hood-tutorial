"""Pictures for the Under the Hood notebooks.

Every table of numbers is drawn as a coloured grid: the darker the cell, the bigger the number.
The colours keep their meaning through the whole notebook:

    blue    query   "what do I need?"        (the question a guest shouts)
    orange  key     "what can I offer?"      (the name tag)
    purple  value   "what I actually say"    (the content a guest passes on)
    teal    the result, and everything that is taken from the cache
    grey    work that has to be done

You do not need to read this file to follow the notebook.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import FancyArrowPatch, Rectangle

Q, K, V, OUT = "#4878d0", "#ee854a", "#956cb4", "#3a9aa8"
INK, GREY, PALE = "#212121", "#9a9a9a", "#ececec"
WORK = "#5a5a5a"                 # work that has to be done (dark grey: blue, orange and purple stay reserved for Q, K and V)
plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold"})


# ---------------------------------------------------------------------------------------------------------------------
# Three small helpers for the real model. The transformers library renamed the cache argument from
# `past_key_values` to `cache` in late 2026; these helpers work with both, so the notebook does not have to care.

def forward(model, ids, cache=None, keep_cache=True):
    """One pass through the model. Returns (scores for the next token, the cache after this pass or None)."""
    import inspect

    import torch
    name = "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"
    extra = {} if cache is None else {name: cache}
    with torch.no_grad():
        out = model(ids, use_cache=keep_cache, **extra)
    new_cache = None
    if keep_cache:
        new_cache = getattr(out, "cache", None)
        if new_cache is None:
            new_cache = out.past_key_values
    return out.logits[0, -1], new_cache


def layer_kv(cache, layer):
    """The keys and the values one layer has stored: two blocks of numbers of the same shape."""
    try:
        return cache.layers[layer].keys, cache.layers[layer].values
    except AttributeError:
        return cache[layer][0], cache[layer][1]


def n_layers(cache):
    return len(cache.layers) if hasattr(cache, "layers") else len(cache)


def cache_bytes(cache):
    """How much memory the cache takes right now."""
    total = 0
    for i in range(n_layers(cache)):
        for block in layer_kv(cache, i):
            total += block.numel() * block.element_size()
    return total


def squeeze_cache(cache, bits):
    """Store every number of the cache with only `bits` bits (a plain, crude rounding), in place.

    Each row of 64 numbers gets its own scale: the largest number of the row maps to the largest step.
    """
    levels = 2 ** (bits - 1) - 1
    for i in range(n_layers(cache)):
        blocks = []
        for block in layer_kv(cache, i):
            scale = block.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / levels
            blocks.append((block / scale).round().clamp(-levels, levels) * scale)
        try:
            cache.layers[i].keys, cache.layers[i].values = blocks
        except AttributeError:
            cache.key_cache[i], cache.value_cache[i] = blocks
    return cache


def _tint(color, t):
    """The colour mixed with white: t = 0 is white, t = 1 is the full colour."""
    r, g, b = to_rgb(color)
    return (1 - t + t * r, 1 - t + t * g, 1 - t + t * b)


def _cells(ax, M, color, fmt="{:.1f}", vmax=None, text=True, x0=0.0, y0=0.0, hatch_mask=None):
    """Draw the numbers of M as cells; the top-left cell sits at (x0, y0). Returns nothing."""
    M = np.atleast_2d(np.asarray(M, dtype=float))
    vmax = vmax or max(1e-9, np.abs(M).max())
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if hatch_mask is not None and hatch_mask[i, j]:
                ax.add_patch(Rectangle((x0 + j, y0 + i), 1, 1, facecolor="white", edgecolor="#d0d0d0", hatch="///", lw=0.6))
                continue
            t = min(1.0, abs(M[i, j]) / vmax)
            ax.add_patch(Rectangle((x0 + j, y0 + i), 1, 1, facecolor=_tint(color, 0.08 + 0.85 * t), edgecolor="white", lw=1.5))
            if text:
                ax.text(x0 + j + 0.5, y0 + i + 0.5, fmt.format(M[i, j]), ha="center", va="center", color="white" if t > 0.6 else INK, fontsize=9)


def _frame(ax, w, h, pad=0.1):
    ax.set_xlim(-pad, w + pad)
    ax.set_ylim(h + pad, -pad)
    ax.set_aspect("equal")
    ax.axis("off")


def grid(M, color=OUT, rows=None, cols=None, title=None, fmt="{:.1f}", ax=None, vmax=None, text=True, hatch_mask=None,
         row_color=INK, col_color=INK):
    """One table of numbers as a coloured grid, with labels for rows and columns."""
    M = np.atleast_2d(np.asarray(M, dtype=float))
    own = ax is None
    if own:
        _, ax = plt.subplots(figsize=(0.72 * M.shape[1] + 1.6, 0.58 * M.shape[0] + 0.9))
    _cells(ax, M, color, fmt, vmax, text, hatch_mask=hatch_mask)
    for i, r in enumerate(rows or []):
        ax.text(-0.2, i + 0.5, r, ha="right", va="center", color=row_color)
    for j, c in enumerate(cols or []):
        ax.text(j + 0.5, -0.15, c, ha="center", va="bottom", fontsize=8 if len(str(c)) > 6 else 8.5, color=col_color)
    _frame(ax, M.shape[1], M.shape[0])
    if title:
        ax.set_title(title, color=color if color != OUT else INK, pad=22 if cols else 8)
    if own:
        plt.show()


def show_qkv(tokens, Qm, Km, Vm, dims_qk=None, dims_v=None):
    """Three things every guest carries: a question, a name tag and something to say."""
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 0.5 * len(tokens) + 1.5))
    grid(Qm, Q, tokens, dims_qk, 'QUERY: "what do I need?"', ax=axes[0])
    grid(Km, K, tokens, dims_qk, 'KEY: the name tag, "what can I offer?"', ax=axes[1])
    grid(Vm, V, tokens, dims_v, 'VALUE: "what I actually say"', ax=axes[2])
    plt.tight_layout()
    plt.show()


def show_match(q, k, who_asks="sat", who_answers="cat"):
    """How well does a question fit a name tag? Multiply position by position, add up."""
    q, k = np.asarray(q, float), np.asarray(k, float)
    n = len(q)
    fig, ax = plt.subplots(figsize=(1.0 * n + 5.2, 2.9))
    vmax = max(np.abs(q).max(), np.abs(k).max(), np.abs(q * k).max())
    _cells(ax, q, Q, vmax=vmax, y0=0)
    _cells(ax, k, K, vmax=vmax, y0=1.25)
    _cells(ax, q * k, OUT, vmax=vmax, y0=2.9)
    ax.text(-0.25, 0.5, f"question of '{who_asks}'", ha="right", va="center", color=Q, fontweight="bold")
    ax.text(-0.25, 1.75, f"name tag of '{who_answers}'", ha="right", va="center", color=K, fontweight="bold")
    ax.text(-0.25, 3.4, "multiplied, cell by cell", ha="right", va="center", color=OUT, fontweight="bold")
    for j in range(n):
        ax.text(j + 0.5, 1.125, "×", ha="center", va="center", color=GREY, fontsize=11)
        ax.text(j + 0.5, 2.55, "↓", ha="center", va="center", color=GREY, fontsize=11)
    ax.text(n + 0.3, 3.4, f"added up  =  {float(q @ k):.1f}", ha="left", va="center", fontsize=12, fontweight="bold")
    ax.text(n + 0.3, 3.95, "the match score", ha="left", va="center", color=GREY)
    ax.set_xlim(-4.2, n + 4.2)
    ax.set_ylim(4.3, -0.2)
    ax.set_aspect("equal")
    ax.axis("off")
    plt.show()


def show_scores(tokens, S, title="Match scores", fmt="{:.1f}", color=OUT, mask=True, mark_row=None, ax=None, note=True):
    """Who (row) listens to whom (column). Hatched cells: a guest who has not arrived yet cannot be heard.

    The names down the side are blue (the guests with their questions), the names along the top are orange
    (the same guests with their name tags).
    """
    S = np.asarray(S, float)
    n = len(tokens)
    hm = np.triu(np.ones((n, n), bool), 1) if mask else None
    own = ax is None
    if own:
        _, ax = plt.subplots(figsize=(0.72 * n + 2.6, 0.55 * n + 1.6))
    vmax = np.abs(np.where(hm, 0, S)).max() if mask else None
    grid(S, color, tokens, tokens, title, fmt, ax=ax, hatch_mask=hm, vmax=vmax, row_color=Q, col_color=K)
    if mark_row is not None:
        ax.add_patch(Rectangle((0, mark_row), mark_row + 1 if mask else n, 1, fill=False, edgecolor=INK, lw=2.2))
    if note:
        ax.text(n / 2 - 1.15, n + 0.4, "row = who asks", ha="right", va="top", color=Q, fontsize=8.5)
        ax.text(n / 2 - 0.85, n + 0.4, "column = whose name tag is read", ha="left", va="top", color=K, fontsize=8.5)
        if "%" in fmt:
            ax.text(n / 2, n + 0.95, "shown in whole percent, so a row can read 99 or 101", ha="center", va="top", color=GREY, fontsize=8)
        ax.set_ylim(n + (1.5 if "%" in fmt else 1.0), -0.1)
    if own:
        plt.show()


def show_row_and_column(tokens, S, who, title=None, fmt="{:.1f}"):
    """One guest appears twice in the table of match scores: as a row (its question) and as a column (its name tag)."""
    S = np.asarray(S, float)
    n = len(tokens)
    name = tokens[who]
    fig, ax = plt.subplots(figsize=(0.72 * n + 7.6, 0.55 * n + 2.3))
    grid(S, OUT, tokens, tokens, None, fmt, ax=ax, row_color=Q, col_color=K)
    ax.add_patch(Rectangle((0, who), n, 1, fill=False, edgecolor=Q, lw=2.6, zorder=5))
    ax.add_patch(Rectangle((who, 0), 1, n, fill=False, edgecolor=K, lw=2.6, zorder=6))
    ax.text(n + 0.35, who + 0.5, f"the ROW of '{name}': the question of '{name}'\nagainst everybody's name tag", ha="left", va="center", color=Q, fontweight="bold", fontsize=9.5)
    ax.text(who + 0.5, n + 0.3, f"the COLUMN of '{name}': the name tag of '{name}'\nagainst everybody's question", ha="center", va="top", color=K, fontweight="bold", fontsize=9.5)
    ax.set_xlim(-1.3, n + 7.6)
    ax.set_ylim(n + 1.5, -0.6)
    ax.set_title(title or f"'{name}' is in the table twice", color=INK, pad=6, loc="left")
    plt.show()


def show_party(tokens, shares, asker, title=None):
    """The party from one guest's point of view: the thicker the line, the more this guest listens."""
    n = asker + 1
    top = max(1.75, 0.7 + 0.35 * asker)                       # the arrows of a late guest arch higher
    fig, ax = plt.subplots(figsize=(1.55 * len(tokens) + 0.6, 2.7 * (top + 1.0) / 2.75))
    for i, t in enumerate(tokens):
        here = i <= asker
        face = Q if i == asker else (_tint(K, 0.25 + 0.75 * float(shares[i])) if here else "white")
        ax.add_patch(plt.Circle((i * 1.6, 0), 0.42, facecolor=face, edgecolor=INK if here else "#c8c8c8", lw=1.4, linestyle="-" if here else "--"))
        ax.text(i * 1.6, 0, t, ha="center", va="center", color="white" if i == asker else (INK if here else "#b0b0b0"), fontweight="bold")
        if not here:
            ax.text(i * 1.6, -0.62, "not here yet", ha="center", va="top", color="#b0b0b0", fontsize=8)
    for i in range(n):
        s = float(shares[i])
        if i == asker:
            ax.text(i * 1.6, -0.62, f"itself {s:.0%}", ha="center", va="top", color=Q, fontsize=8.5)
            continue
        ax.add_patch(FancyArrowPatch((asker * 1.6 - 0.2, 0.42), (i * 1.6 + 0.1, 0.44), connectionstyle="arc3,rad=0.42", arrowstyle="-|>",
                                     mutation_scale=9 + 10 * s, lw=0.6 + 7 * s, color=_tint(K, 0.35 + 0.65 * s)))
        ax.text(i * 1.6, -0.62, f"{s:.0%}", ha="center", va="top", color=INK, fontsize=9.5, fontweight="bold" if s > 0.3 else "normal")
    ax.set_xlim(-0.8, (len(tokens) - 1) * 1.6 + 0.8)
    ax.set_ylim(-1.0, top)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title or f"'{tokens[asker]}' shouts its question. How much does it listen to each guest?")
    plt.show()


# ---------------------------------------------------------------------------------------------------------------------
# The model and the data. One convention holds in every picture below: a part of the MODEL is a box with a heavy
# dark frame (it sits in the file before any text arrives). DATA has no frame (it is made for one text).

def _box(ax, x, y, w, h, text=None, face="#f1f1f1", lw=1.9, size=9, weight="bold", color=INK, edge=INK, z=2):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.14", facecolor=face, edgecolor=edge, lw=lw, zorder=z))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, fontweight=weight, color=color, zorder=z + 1, linespacing=1.25)


def _strip(ax, x, y, k, color, c=0.3, seed=0, lo=0.2):
    """A vector as a strip of k small cells, centred on the height y. The shades mean nothing."""
    rng = np.random.default_rng(seed)
    for j, t in enumerate(rng.random(k)):
        ax.add_patch(Rectangle((x + j * c, y - c / 2), c, c, facecolor=_tint(color, lo + 0.7 * t), edgecolor="white", lw=0.8))


def _arrow(ax, p0, p1, color=GREY, lw=1.1, rad=0.0, scale=10, z=3):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=scale, lw=lw, color=color, connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=0, shrinkB=0, zorder=z))


def show_map(here=None):
    """The map of the whole text: what is in the model file, what arrives, what is made for one text, what is kept.

    here: None (the whole map) or "part 1" ... "part 4": the stretch of the map that this part walks through
    stays bright, the rest is faded.
    """
    fig, ax = plt.subplots(figsize=(9.4, 3.55))
    rows = (3.75, 4.4, 5.05)                                          # three guests
    names = ("The", "cat", "sat")
    c = 0.3
    right = 22.9

    # ---- the three bands
    ax.add_patch(Rectangle((-0.1, 0.0), right + 0.2, 2.4, facecolor="#f4f4f4", edgecolor="none", zorder=0))
    ax.add_patch(Rectangle((-0.1, 6.35), right + 0.2, 1.75, facecolor=_tint(OUT, 0.10), edgecolor="none", zorder=0))
    for y, head, sub in ((0.75, "THE MODEL", "in the file before\nany text arrives"), (4.0, "DATA", "made fresh\nfor every text"), (6.95, "KEPT", "for the next\ntoken")):
        ax.text(0.1, y, head, ha="left", va="center", fontsize=10, fontweight="bold", color=INK)
        ax.text(0.1, y + 0.72, sub, ha="left", va="center", fontsize=8, color=INK, linespacing=1.15)

    # ---- data: text -> guests -> vectors -> Q K V -> match scores -> shares -> mixture -> updated vector -> next token
    x_guest, x_vec, n_vec = 3.55, 4.35, 5
    x_q, x_k, x_v, n_qkv = 6.95, 8.5, 10.05, 3
    x_sc, x_sh, s = 12.05, 14.25, 0.45
    x_mix, n_mix, x_up, x_next = 16.45, 4, 18.65, 21.9
    for i, (y, t) in enumerate(zip(rows, names)):
        ax.add_patch(plt.Circle((x_guest, y), 0.29, facecolor="white", edgecolor=INK, lw=1.2, zorder=3))
        ax.text(x_guest, y, t, ha="center", va="center", fontweight="bold", fontsize=7.5, zorder=4)
        _strip(ax, x_vec, y, n_vec, WORK, c, seed=i)
        for x, color, seed in ((x_q, Q, 10), (x_k, K, 20), (x_v, V, 30)):
            _strip(ax, x, y, n_qkv, color, c, seed=seed + i)
        _strip(ax, x_mix, y, n_mix, OUT, c, seed=40 + i)
        _strip(ax, x_up, y, n_vec, WORK, c, seed=50 + i)
    for x in (x_sc, x_sh):                                            # two small triangles: who with whom
        for i in range(3):
            for j in range(3):
                xy = (x + j * s, rows[1] - 1.5 * s + i * s)
                if j > i:
                    ax.add_patch(Rectangle(xy, s, s, facecolor="white", edgecolor="#d0d0d0", hatch="////", lw=0.5))
                else:
                    ax.add_patch(Rectangle(xy, s, s, facecolor=_tint(OUT, 0.25 + 0.2 * ((i * 2 + j) % 3)), edgecolor="white", lw=0.9))
    ax.add_patch(plt.Circle((x_next, rows[1]), 0.34, facecolor="white", edgecolor=INK, lw=1.2, linestyle="--", zorder=3))
    ax.text(x_next, rows[1], "on", ha="center", va="center", fontweight="bold", fontsize=8, zorder=4)
    ym = rows[1]
    for x0, x1 in ((x_guest + 0.36, x_vec - 0.08), (x_vec + n_vec * c + 0.1, x_q - 0.12), (x_v + n_qkv * c + 0.1, x_sc - 0.12), (x_sc + 3 * s + 0.1, x_sh - 0.1),
                   (x_sh + 3 * s + 0.1, x_mix - 0.12), (x_mix + n_mix * c + 0.1, x_up - 0.12), (x_up + n_vec * c + 0.1, x_next - 0.42)):
        _arrow(ax, (x0, ym), (x1, ym))
    top, bottom = 3.18, 5.42
    ax.text(x_guest, top + 0.1, "your text", ha="center", va="bottom", fontsize=8, color=INK)
    for x, text, color in ((x_q + n_qkv * c / 2, "question", Q), (x_k + n_qkv * c / 2, "name tag", K), (x_v + n_qkv * c / 2, "content", V)):
        ax.text(x, top + 0.1, text, ha="center", va="bottom", fontsize=8, color=color, fontweight="bold")
    for x, text in ((x_vec + n_vec * c / 2, "the vector\nof every guest"), (x_sc + 1.5 * s, "match\nscores"), (x_sh + 1.5 * s, "shares"), (x_mix + n_mix * c / 2, "mixture"),
                    (x_up + n_vec * c / 2, "the vector,\nupdated"), (x_next, "the next\ntoken")):
        ax.text(x, bottom, text, ha="center", va="top", fontsize=8, color=INK, linespacing=1.15)

    # ---- the model: the boxes sit above the data that they make
    def makes(x):
        _arrow(ax, (x, 2.02), (x, 2.82), color=INK, lw=1.2)

    _box(ax, 3.95, 0.62, 2.3, 1.4, "embedding\nmatrix", size=8.5)
    makes(x_vec + n_vec * c / 2)
    _box(ax, 6.55, 0.62, 4.8, 1.4, None)
    for x, name, color in ((x_q + n_qkv * c / 2, "question\nmatrix", Q), (x_k + n_qkv * c / 2, "name tag\nmatrix", K), (x_v + n_qkv * c / 2, "content\nmatrix", V)):
        ax.text(x, 1.32, name, ha="center", va="center", fontsize=8, fontweight="bold", color=color, zorder=4, linespacing=1.2)
        makes(x)
    ax.text((x_sc + x_mix + n_mix * c) / 2, 1.32, "no learned numbers here:\nmultiply, add up, divide", ha="center", va="center", fontsize=8.5, color="#6b6b6b", style="italic", linespacing=1.3)
    _box(ax, 18.4, 0.62, 2.0, 1.4, "neurons", size=8.5)
    makes(x_up + n_vec * c / 2)
    _box(ax, 20.85, 0.62, 2.0, 1.4, "choice of\nthe next\ntoken", size=7.8)
    makes(x_next)
    ax.plot([6.55, 6.55, 20.4, 20.4], [0.44, 0.3, 0.3, 0.44], color=INK, lw=1.0)
    ax.text((6.55 + 20.4) / 2, 0.2, "one layer   (a model has many layers: 30 in the model of part 4)", ha="center", va="bottom", fontsize=8, color=INK)

    # ---- what is kept
    _arrow(ax, (x_k + n_qkv * c / 2, 5.92), (x_k + n_qkv * c / 2, 6.72), color=K, lw=1.4)
    _arrow(ax, (x_v + n_qkv * c / 2, 5.92), (x_v + n_qkv * c / 2, 6.72), color=V, lw=1.4)
    ax.add_patch(Rectangle((8.05, 6.76), 3.3, 0.95, facecolor="white", edgecolor=OUT, lw=1.6, zorder=2))
    for j in range(4):
        ax.add_patch(Rectangle((8.35 + j * c, 7.08), c, c, facecolor=_tint(K, 0.3 + 0.12 * (j % 3)), edgecolor="white", lw=0.8, zorder=3))
        ax.add_patch(Rectangle((9.9 + j * c, 7.08), c, c, facecolor=_tint(V, 0.3 + 0.12 * ((j + 1) % 3)), edgecolor="white", lw=0.8, zorder=3))
    ax.text(11.6, 7.0, "THE SHELF (KV cache): name tags and contents", ha="left", va="center", fontsize=8.5, fontweight="bold", color=INK, zorder=10 if here == "part 3" else 3)
    ax.text(11.6, 7.5, "questions, match scores and shares: used once, thrown away", ha="left", va="center", fontsize=8, color="#6b6b6b",
            zorder=10 if here == "part 3" else 3)

    # ---- "you are here": everything outside the frame is faded
    if here is not None:
        x0, x1, y0, y1 = {"part 1": (6.4, 13.6, 2.62, 6.15), "part 2": (11.8, 18.05, 2.62, 6.15), "part 3": (8.0, 11.42, 2.62, 7.85),
                          "part 4": (3.75, right, -0.22, 2.3)}[here]
        fade = dict(facecolor="white", alpha=0.74, edgecolor="none", zorder=8)
        ax.add_patch(Rectangle((2.82, -0.4), x0 - 2.82, 8.7, **fade))
        ax.add_patch(Rectangle((x1, -0.4), right + 0.2 - x1, 8.7, **fade))
        ax.add_patch(Rectangle((x0, -0.4), x1 - x0, y0 + 0.4, **fade))
        ax.add_patch(Rectangle((x0, y1), x1 - x0, 8.3 - y1, **fade))
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=INK, lw=1.5, linestyle=(0, (4, 3)), zorder=9))
        beside = here in ("part 1", "part 3")          # under these two frames run the arrows to the shelf
        lx, ly, va = (x1 + 0.2, y0 + 0.28, "center") if beside else ((x0 + x1) / 2, y1 + 0.12, "top")
        ax.text(lx, ly, f"{here} is about this stretch", ha="left" if beside else "center", va=va, fontsize=8.5, fontweight="bold", color=INK, zorder=10,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.set_xlim(-0.1, right + 0.1)
    ax.set_ylim(8.1, -0.3)
    ax.set_aspect("equal")
    ax.axis("off")
    plt.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    plt.show()


def show_lookup(words, E, kinds, sentence):
    """From a token to a guest: the embedding matrix has one row for every word it knows, a guest gets a copy of its row."""
    E = np.asarray(E, float)
    n, d = E.shape
    fig, ax = plt.subplots(figsize=(0.5 * (2 * d + 10.2), 0.5 * (n + 2.3)))
    x1 = d + 4.6                                                       # where the vectors of the guests start
    _cells(ax, E, WORK, fmt="{:g}", vmax=2.0)
    ax.add_patch(Rectangle((0, 0), d, n, fill=False, edgecolor=INK, lw=2.2, zorder=5))
    for i, w in enumerate(words):
        ax.text(-0.2, i + 0.5, w, ha="right", va="center")
    for j, k in enumerate(kinds):
        ax.text(j + 0.5, -0.15, k, ha="center", va="bottom", fontsize=7.5)
        ax.text(x1 + j + 0.5, 1.85, k, ha="center", va="bottom", fontsize=7.5)
    for g, w in enumerate(sentence):
        r = words.index(w)
        _cells(ax, E[r], WORK, fmt="{:g}", vmax=2.0, x0=x1, y0=g + 2.0)
        ax.text(x1 + d + 0.2, g + 2.5, f"guest {g + 1}: {w}", ha="left", va="center")
        _arrow(ax, (d + 0.1, r + 0.5), (x1 - 0.1, g + 2.5), color=GREY, lw=0.9, scale=8)
    ax.text(d / 2, n + 0.3, "THE MODEL: the embedding matrix,\none row for every word it knows", ha="center", va="top", fontsize=9, fontweight="bold")
    ax.text(x1 + d / 2, n + 0.3, "DATA: the vectors of the six guests,\neach one a copy of a row", ha="center", va="top", fontsize=9, fontweight="bold")
    ax.set_xlim(-1.9, x1 + d + 3.6)
    ax.set_ylim(n + 1.45, -0.75)
    ax.set_aspect("equal")
    ax.axis("off")
    plt.show()


def show_matrix_at_work(x, W, in_names, out_names, color, guest, makes, matrix_name):
    """One vector goes through one matrix: every row of the matrix gives one number of the result (a dot product)."""
    x, W = np.asarray(x, float), np.asarray(W, float)
    rows, d = W.shape
    out = W @ x
    fig, ax = plt.subplots(figsize=(0.62 * (d + 12.3), 0.5 * rows + 2.35))
    vmax = max(2.0, np.abs(W).max())
    _cells(ax, x, WORK, fmt="{:g}", vmax=vmax)
    for j, k in enumerate(in_names):
        ax.text(j + 0.5, -0.15, k, ha="center", va="bottom", fontsize=8)
        if x[j]:
            ax.add_patch(Rectangle((j, 1.6), 1, rows, facecolor=_tint(color, 0.16), edgecolor="none", zorder=1))
    y0 = 1.6
    for i in range(rows):
        for j in range(d):
            ax.add_patch(Rectangle((j, y0 + i), 1, 1, facecolor="none", edgecolor="#c8c8c8", lw=0.8, zorder=2))
            ax.text(j + 0.5, y0 + i + 0.5, f"{W[i, j]:g}", ha="center", va="center", fontsize=9, zorder=3,
                    color=INK if W[i, j] else "#b5b5b5", fontweight="bold" if (W[i, j] and x[j]) else "normal")
        ax.text(-0.25, y0 + i + 0.5, f"row {i + 1}: {out_names[i]}", ha="right", va="center", color=color, fontsize=9)
        ax.text(d + 0.75, y0 + i + 0.5, "→", ha="center", va="center", color=GREY, fontsize=12)
        _cells(ax, out[i], color, fmt="{:g}", vmax=2.0, x0=d + 1.5, y0=y0 + i)
    ax.add_patch(Rectangle((0, y0), d, rows, fill=False, edgecolor=INK, lw=2.2, zorder=5))
    ax.text(-0.25, 0.5, f"the vector of '{guest}'", ha="right", va="center", fontweight="bold")
    ax.text(d / 2, 1.1, "× position by position, added up: once for every row of the matrix", ha="center", va="center", color=GREY, fontsize=8.5)
    ax.text(d / 2, y0 + rows + 0.25, f"THE MODEL: {matrix_name}", ha="center", va="top", fontsize=9, fontweight="bold")
    ax.text(d + 2.75, y0 + rows / 2, f"{makes} of '{guest}'\n(read it from top to bottom)", ha="left", va="center", color=color, fontweight="bold", fontsize=9)
    ax.set_xlim(-5.6, d + 6.7)
    ax.set_ylim(y0 + rows + 0.85, -0.75)
    ax.set_aspect("equal")
    ax.axis("off")
    plt.show()


def show_file_contents(parts, title="What is in the file of the model"):
    """The learned numbers of a model, by what they are for. parts: list of (label, how many numbers, colour or None)."""
    total = sum(p[1] for p in parts)
    fig, ax = plt.subplots(figsize=(9.4, 2.55))
    greys = ["#7d7d7d", "#b4b4b4", "#d6d6d6", "#9b9b9b", "#c6c6c6"]
    x, g, colors = 0.0, 0, []
    for label, count, color in parts:
        w = count / total * 100
        if color is None:
            color, g = greys[g % len(greys)], g + 1
        colors.append(color)
        ax.add_patch(Rectangle((x, 0), w, 1, facecolor=color, edgecolor="white", lw=1.2))
        if w > 9:
            ax.text(x + w / 2, 0.5, f"{w:.0f} %", ha="center", va="center", fontsize=9.5, fontweight="bold", color="white" if color in greys[:1] or color in (Q, K, V) else INK)
        x += w
    ax.add_patch(Rectangle((0, 0), 100, 1, fill=False, edgecolor=INK, lw=2.0))
    per_row = (len(parts) + 1) // 2
    for k, ((label, count, _), color) in enumerate(zip(parts, colors)):
        lx, ly = (k % per_row) * (100 / per_row), 1.55 + (k // per_row) * 1.05
        ax.add_patch(Rectangle((lx, ly - 0.2), 1.6, 0.4, facecolor=color, edgecolor="white"))
        ax.text(lx + 2.3, ly, f"{label}\n{count:,}  ({count / total * 100:.1f} %)", ha="left", va="center", fontsize=8.5, linespacing=1.2)
    ax.set_title(f"{title}: {total:,} learned numbers", pad=6)
    ax.set_xlim(-0.5, 100.5)
    ax.set_ylim(3.25, -0.1)
    ax.axis("off")
    plt.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.02)
    plt.show()


def show_parallel(n=6):
    """Which match scores can be worked out at the same time? The number in a cell is the step at which it is worked out."""
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.5))
    cases = (("One calculator, reading a text", "one match score after another", lambda i, j, k: k),
             ("A chip with thousands of calculators,\nreading a text", "all match scores in one go", lambda i, j, k: 1),
             ("The same chip, writing a text", "one row per step: the next guest\ndoes not exist yet", lambda i, j, k: i + 1))
    for ax, (title, note, step) in zip(axes, cases):
        k, last = 0, 0
        for i in range(n):
            for j in range(n):
                if j > i:
                    ax.add_patch(Rectangle((j, i), 1, 1, facecolor="white", edgecolor="#d0d0d0", hatch="///", lw=0.6))
                    continue
                k += 1
                s = step(i, j, k)
                last = max(last, s)
                ax.add_patch(Rectangle((j, i), 1, 1, facecolor=WORK, edgecolor="white", lw=1.2))
                ax.text(j + 0.5, i + 0.5, str(s), ha="center", va="center", color="white", fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.text(n / 2, n + 0.3, f"{last} step{'s' if last > 1 else ''}", ha="center", va="top", fontsize=10.5, fontweight="bold")
        ax.text(n / 2, n + 1.0, note, ha="center", va="top", fontsize=8.5, color="#6b6b6b", linespacing=1.2)
        ax.set_xlim(-0.1, n + 0.1)
        ax.set_ylim(n + 2.0, -0.1)
        ax.set_aspect("equal")
        ax.axis("off")
    plt.tight_layout()
    plt.show()


def show_neuron(inputs, weights, labels, verdict=("the neuron fires", "the neuron stays quiet")):
    """One neuron: every input is multiplied by its weight, the products are added up, the sum decides the output."""
    inputs, weights = np.asarray(inputs, float), np.asarray(weights, float)
    total = float(inputs @ weights)
    n = len(inputs)
    fig, ax = plt.subplots(figsize=(9.4, 0.72 * n + 0.9))
    ys = np.arange(n) * 1.15
    mid = ys.mean()
    for y, x, w, label in zip(ys, inputs, weights, labels):
        ax.text(-0.35, y, label, ha="right", va="center", fontsize=9)
        ax.add_patch(plt.Circle((0.2, y), 0.36, facecolor="white", edgecolor=INK, lw=1.3, zorder=3))
        ax.text(0.2, y, f"{x:g}", ha="center", va="center", fontsize=9.5, zorder=4)
        ax.plot([0.56, 4.05], [y, mid], color=WORK, lw=0.8 + 1.6 * abs(w), ls="-" if w >= 0 else (0, (4, 2)), zorder=1)
        ax.text(1.75, y + (mid - y) * 0.36 - 0.2, f"× {w:g}".replace("-", "−"), ha="center", va="center", fontsize=9, fontweight="bold",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.0), zorder=2)
    ax.add_patch(plt.Circle((4.6, mid), 0.6, facecolor="#f1f1f1", edgecolor=INK, lw=1.9, zorder=3))
    ax.text(4.6, mid - 0.15, "add up", ha="center", va="center", fontsize=6.8, zorder=4)
    ax.text(4.6, mid + 0.2, f"{total:g}".replace("-", "−"), ha="center", va="center", fontsize=10, fontweight="bold", zorder=4)
    _arrow(ax, (5.25, mid), (6.3, mid), color=INK)
    _box(ax, 6.35, mid - 0.5, 2.3, 1.0, "above 0?", size=9)
    _arrow(ax, (8.7, mid), (9.75, mid), color=INK)
    ax.text(9.9, mid, verdict[0] if total > 0 else verdict[1], ha="left", va="center", fontsize=10, fontweight="bold")
    ax.text(1.75, ys[-1] + 0.75, "the weights: set by training", ha="center", va="center", fontsize=8.5, color="#6b6b6b")
    ax.set_xlim(-5.6, 13.6)
    ax.set_ylim(ys[-1] + 1.05, -0.6)
    ax.set_aspect("equal")
    ax.axis("off")
    plt.show()


def show_tower(layers=30, heads=9, width=576):
    """Parties side by side and parties on top of each other: the way of one guest through the model, from the bottom up."""
    fig, ax = plt.subplots(figsize=(10.6, 5.3))
    c = 0.28

    def vector(y, seed, label, bold=False):
        _strip(ax, 6.0 - 4.5 * c, y, 9, WORK, c, seed=seed)
        ax.text(7.55, y, label, ha="left", va="center", fontsize=8.5, fontweight="bold" if bold else "normal", linespacing=1.2)

    def layer(y, name):                                               # y: the bottom edge of the layer; the picture is read from the bottom up
        ax.add_patch(Rectangle((1.3, y - 2.55), 8.4, 2.55, facecolor="#fafafa", edgecolor="#bdbdbd", lw=1.0, ls=(0, (4, 3)), zorder=0))
        ax.text(1.92, y - 1.27, name, ha="center", va="center", rotation=90, fontsize=8.5, color="#6b6b6b", fontweight="bold")
        _box(ax, 2.55, y - 1.05, 6.9, 0.85, None)
        for h in range(heads):
            cx = 3.1 + h * (5.8 / (heads - 1))
            ax.add_patch(plt.Circle((cx, y - 0.62), 0.13, facecolor=Q, edgecolor="none", zorder=4))      # one head = one question of its own
        ax.text(9.95, y - 0.62, f"attention: {heads} parties side by side (heads)", ha="left", va="center", fontsize=8.5)
        _box(ax, 2.55, y - 2.3, 6.9, 0.85, "neurons", size=8.5)
        ax.text(9.95, y - 1.87, "neurons: every guest on its own", ha="left", va="center", fontsize=8.5)
        _arrow(ax, (6.0, y + 0.02), (6.0, y - 0.18), color=INK, scale=8)
        _arrow(ax, (6.0, y - 1.08), (6.0, y - 1.42), color=INK, scale=8)
        _arrow(ax, (6.0, y - 2.33), (6.0, y - 2.75), color=INK, scale=8)

    vector(9.6, 1, f"the vector of the guest when it comes in:\nits row of the embedding matrix ({width} numbers)")
    layer(9.2, "layer 1")
    vector(6.25, 2, "the same vector, with what layer 1 added to it")
    layer(5.85, "layer 2")
    vector(2.9, 3, "the same vector, with what layers 1 and 2 added to it")
    ax.text(6.0, 2.3, "⋮", ha="center", va="center", fontsize=16, color=GREY)
    ax.text(7.55, 2.3, f"... and so on, up to layer {layers}", ha="left", va="center", fontsize=8.5, color="#6b6b6b")
    vector(1.65, 4, f"the vector after layer {layers}", bold=False)
    _arrow(ax, (6.0, 1.42), (6.0, 1.0), color=INK, scale=8)
    _box(ax, 3.9, 0.15, 4.2, 0.8, "choice of the next token", size=8.5)
    ax.annotate("", xy=(0.55, 0.4), xytext=(0.55, 9.75), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.2))
    ax.text(0.3, 5.0, "the way of one guest: from the bottom to the top", ha="center", va="center", rotation=90, fontsize=8.5, color="#6b6b6b")
    ax.set_xlim(-0.1, 18.7)
    ax.set_ylim(10.1, 0.0)
    ax.set_aspect("equal")
    ax.axis("off")
    plt.show()


def show_shared_tags(heads=9, sets=3):
    """Grouped-query attention: several parties share one set of name tags and contents, each party keeps its own questions."""
    per = heads // sets
    fig, axes = plt.subplots(2, 1, figsize=(7.4, 5.0))
    for ax, shared in zip(axes, (False, True)):
        n_sets = sets if shared else heads
        for h in range(heads):
            x = h * 1.6
            ax.add_patch(Rectangle((x, 0), 1.3, 0.62, facecolor=_tint(Q, 0.55), edgecolor="white"))
            ax.text(x + 0.65, 0.31, f"party {h + 1}", ha="center", va="center", fontsize=8, color=INK)
        for s in range(n_sets):
            w = (per * 1.6 - 0.3) if shared else 1.3
            x = s * (per * 1.6 if shared else 1.6)
            ax.add_patch(Rectangle((x, 1.05), w, 0.62, facecolor=_tint(K, 0.6), edgecolor="white"))
            ax.add_patch(Rectangle((x, 1.75), w, 0.62, facecolor=_tint(V, 0.6), edgecolor="white"))
            ax.text(x + w / 2, 1.36, "name tags", ha="center", va="center", fontsize=8 if shared else 7.4)
            ax.text(x + w / 2, 2.06, "contents", ha="center", va="center", fontsize=8 if shared else 7.4)
            for h in range(per if shared else 1):
                hx = (s * per + h) * 1.6 + 0.65 if shared else x + 0.65
                ax.plot([hx, hx], [0.64, 1.03], color=GREY, lw=0.9)
        ax.add_patch(Rectangle((-0.15, 0.93), heads * 1.6 + 0.0, 1.56, fill=False, edgecolor=OUT, lw=1.6))
        ax.text(-0.15, -0.22, "every party asks its own questions (Q): asked, not kept", ha="left", va="bottom", fontsize=8.5, color=Q)
        ax.text(-0.15, 2.68, f"ON THE SHELF: {n_sets} sets of name tags (K) and contents (V)", ha="left", va="top", fontsize=8.5, fontweight="bold")
        ax.set_title(f"{sets} parties share one set: {heads} parties, {sets} sets" if shared else f"Every party with its own name tags and contents: {heads} parties, {heads} sets",
                     loc="left", fontsize=10)
        ax.set_xlim(-0.3, heads * 1.6 + 0.0)
        ax.set_ylim(3.15, -0.75)
        ax.set_aspect("equal")
        ax.axis("off")
    plt.tight_layout()
    plt.show()


def bit_levels(row, bits):
    """The values that a number of this row can take when the row is stored with `bits` bits (the rounding of squeeze_cache)."""
    row = np.asarray(row, float)
    steps = 2 ** (bits - 1) - 1
    scale = max(np.abs(row).max(), 1e-8) / steps
    return np.arange(-steps, steps + 1) * scale


def show_bits(row, index, bits_list=(8, 4, 2)):
    """One number of the shelf, stored with fewer and fewer bits: the ticks are the only values the number may take."""
    row = np.asarray(row, float)
    value = float(row[index])
    top = np.abs(row).max()
    fig, axes = plt.subplots(len(bits_list), 1, figsize=(9.6, 1.25 * len(bits_list) + 0.5))
    for ax, bits in zip(np.atleast_1d(axes), bits_list):
        levels = bit_levels(row, bits)
        stored = levels[np.abs(levels - value).argmin()]
        ax.plot([-top, top], [0, 0], color=INK, lw=1.0)
        ax.vlines(levels, -0.32 if len(levels) > 40 else -0.5, 0.32 if len(levels) > 40 else 0.5, color=WORK, lw=0.5 if len(levels) > 40 else 1.4)
        ax.plot([value], [0], marker="v", color=INK, markersize=8, zorder=5, clip_on=False)
        ax.text(value, 0.72, f"the number: {value:.4f}", ha="center", va="bottom", fontsize=8.5)
        ax.plot([stored], [0], marker="o", color=OUT, markersize=9, zorder=4, clip_on=False)
        ax.text(stored, -0.78, f"stored as {stored:.4f}", ha="center", va="top", fontsize=8.5, color=OUT, fontweight="bold")
        ax.text(-top * 1.04, 0, f"{bits} bits\n{len(levels)} possible values", ha="right", va="center", fontsize=9, fontweight="bold", linespacing=1.3)
        ax.set_xlim(-top * 1.02, top * 1.02)
        ax.set_ylim(-1.6, 1.6)
        ax.axis("off")
    plt.subplots_adjust(left=0.2, right=0.97, top=0.95, bottom=0.05, hspace=0.25)
    plt.show()


def show_mix(tokens, shares, Vm, dims_v=None, asker=None):
    """The deal: every guest's content, weighted by how much the asker listens, added into one row."""
    Vm = np.asarray(Vm, float)
    n, d = Vm.shape
    shares = np.asarray(shares, float)[:n]
    out = shares @ Vm
    fig, ax = plt.subplots(figsize=(0.8 * d + 6.2, 0.5 * n + 2.2))
    vmax = np.abs(Vm).max()
    _cells(ax, shares.reshape(-1, 1), OUT, fmt="{:.0%}", vmax=1.0, x0=0)
    _cells(ax, Vm, V, vmax=vmax, x0=2.2)
    _cells(ax, out.reshape(1, -1), OUT, vmax=vmax, x0=2.2, y0=n + 0.9, fmt="{:.2f}")
    for i, t in enumerate(tokens[:n]):
        ax.text(-0.25, i + 0.5, t, ha="right", va="center")
        ax.text(1.6, i + 0.5, "×", ha="center", va="center", color=GREY, fontsize=11)
    for j, c in enumerate(dims_v or []):
        ax.text(2.2 + j + 0.5, -0.15, c, ha="center", va="bottom", fontsize=8.5)
    ax.text(0.5, -0.15, "share", ha="center", va="bottom", fontsize=8.5, color=OUT)
    ax.text(2.2 + d / 2, n + 0.45, "↓  added up, column by column", ha="center", va="center", color=GREY)
    ax.text(2.0, n + 1.4, f"what '{tokens[asker if asker is not None else n - 1]}' takes away", ha="right", va="center", color=OUT, fontweight="bold")
    ax.set_xlim(-4.4, 2.2 + d + 0.3)
    ax.set_ylim(n + 2.1, -0.75)
    ax.set_aspect("equal")
    ax.axis("off")
    plt.show()


def show_after_deal(guest="sat"):
    """What becomes of a mixture in a real model: it is added to the vector of the guest (upper row), the neurons work
    on the updated vector, and the next layer makes a new question, a new name tag and a new content out of it (lower row)."""
    fig, ax = plt.subplots(figsize=(7.0, 2.75))
    c, k = 0.3, 8
    w = k * c
    y1, y2 = 1.15, 3.95
    x_vec, x_mix, x_new = 0.6, 4.5, 8.7

    def updated(x, y):                                                # the updated vector: the old vector with the mixture inside it
        _strip(ax, x, y, k, WORK, c, seed=1)
        for j in range(k):
            ax.add_patch(Rectangle((x + j * c + 0.085, y - c / 2 + 0.085), c - 0.17, c - 0.17, facecolor=_tint(OUT, 0.85), edgecolor="none", zorder=3))

    def label(x, y, lines, color=INK, bold=False):
        ax.text(x + w / 2, y - 0.42, lines, ha="center", va="bottom", fontsize=8.5, color=color, fontweight="bold" if bold else "normal", linespacing=1.2)

    def step(x, y, n, text, ha="center"):
        ax.text(x, y, f"{n}  {text}", ha=ha, va="top", fontsize=8, color="#6b6b6b", linespacing=1.2)

    # upper row: the vector + the mixture = the updated vector
    _strip(ax, x_vec, y1, k, WORK, c, seed=1)
    label(x_vec, y1, f"the vector of '{guest}'\nas it came to the party")
    ax.text((x_vec + w + x_mix) / 2, y1, "+", ha="center", va="center", fontsize=14)
    _strip(ax, x_mix, y1, k, OUT, c, seed=5)
    label(x_mix, y1, f"the mixture:\nwhat '{guest}' heard", color=OUT, bold=True)
    ax.text((x_mix + w + x_new) / 2, y1, "=", ha="center", va="center", fontsize=14)
    updated(x_new, y1)
    label(x_new, y1, f"the updated vector of '{guest}':\nwhat it was + what it heard")
    step((x_vec + w + x_mix) / 2, y1 + 0.5, 1, "added,\nposition by position")

    # lower row: the updated vector -> the neurons -> the three matrices of the next layer -> a new question, name tag, content
    updated(x_vec, y2)
    label(x_vec, y2, "the updated vector")
    _arrow(ax, (x_vec + w + 0.2, y2), (3.85, y2), color=INK)
    _box(ax, 3.9, y2 - 0.45, 1.8, 0.9, "neurons", size=8.5)
    _arrow(ax, (5.8, y2), (6.45, y2), color=INK)
    _box(ax, 6.5, y2 - 0.45, 2.8, 0.9, "three matrices\nof the next layer", size=8)
    for dy, color, name in ((-0.75, Q, "a new question"), (0.0, K, "a new name tag"), (0.75, V, "a new content")):
        _arrow(ax, (9.4, y2 + dy * 0.35), (10.0, y2 + dy), color=GREY, scale=8)
        _strip(ax, 10.1, y2 + dy, 4, color, c, seed=3)
        ax.text(11.5, y2 + dy, name, ha="left", va="center", fontsize=8.5, color=color, fontweight="bold")
    step(4.8, y2 + 0.6, 2, "the neurons\nwork on it")
    step(7.9, y2 + 0.6, 3, "the next party\nstarts from it")

    ax.set_xlim(-0.3, 13.7)
    ax.set_ylim(5.45, -0.05)
    ax.set_aspect("equal")
    ax.axis("off")
    plt.show()


def show_steps(tokens, cache, start=1):
    """Writing a text = one new guest per step. Which cells of the party have to be worked out at each step?

    cache=False: the whole party is replayed at every step.   cache=True: only the newcomer's row is new.
    """
    n = len(tokens)
    steps = list(range(start, n + 1))
    fig, axes = plt.subplots(1, len(steps), figsize=(2.15 * len(steps), 2.75))
    total = 0
    for ax, t in zip(np.atleast_1d(axes), steps):
        for i in range(n):
            for j in range(n):
                if i >= t or j >= t:
                    face, edge = "white", "#e6e6e6"
                elif j > i:
                    face, edge = "white", "#d0d0d0"
                elif cache and i < t - 1:
                    face, edge = _tint(OUT, 0.28), "white"
                else:
                    face, edge = WORK, "white"
                ax.add_patch(Rectangle((j, i), 1, 1, facecolor=face, edgecolor=edge, lw=1.0, hatch="///" if (j > i and i < t and j < t) else None))
        new = t if cache else t * (t + 1) // 2
        total += new
        ax.set_title(f"guest {t}: '{tokens[t - 1]}'", fontsize=9.5, fontweight="normal")
        ax.text(n / 2, n + 0.35, f"{new} to work out", ha="center", va="top", fontsize=9, fontweight="bold", color=WORK)
        ax.set_xlim(-0.1, n + 0.1)
        ax.set_ylim(n + 1.3, -0.1)
        ax.set_aspect("equal")
        ax.axis("off")
    fig.suptitle(("WITH the cache: only the newcomer asks" if cache else "WITHOUT a cache: everybody asks again, every time") + f"      (total {total} match scores)",
                 fontsize=11, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.show()


def show_work(n=200):
    """Match scores to work out while writing n tokens: with and without the cache."""
    steps = np.arange(1, n + 1)
    without, with_ = np.cumsum(steps * (steps + 1) // 2), np.cumsum(steps)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.3))
    axes[0].plot(steps, steps * (steps + 1) // 2, color=WORK, lw=2.2, label="without a cache")
    axes[0].plot(steps, steps, color=OUT, lw=2.2, label="with the cache")
    axes[0].set_title("Work for ONE new token")
    axes[0].set_xlabel("tokens already in the text")
    axes[0].set_ylabel("match scores to work out")
    axes[1].plot(steps, without, color=WORK, lw=2.2, label="without a cache")
    axes[1].plot(steps, with_, color=OUT, lw=2.2, label="with the cache")
    axes[1].set_title(f"Work for the WHOLE text of {n} tokens")
    axes[1].set_xlabel("tokens written")
    axes[1].text(n, without[-1], f" {without[-1]:,}", va="center", color=WORK)
    axes[1].text(n, with_[-1], f" {with_[-1]:,}", va="bottom", color=OUT)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{int(v):,}"))
    plt.tight_layout()
    plt.show()


def show_shelf(layers, tag_sets, tokens, numbers, shown_layers=4, shown_tokens=12, title=None):
    """The cache as a shelf: for every layer one block of name tags (keys) and one block of contents (values)."""
    fig, ax = plt.subplots(figsize=(10.5, 0.62 * shown_layers + 1.7))
    w = shown_tokens
    for r in range(shown_layers):
        y = r * 1.25
        label = f"layer {r + 1}" if r < shown_layers - 1 else f"layer {layers}"
        if r == shown_layers - 2 and layers > shown_layers:
            ax.text(-0.4, y + 0.5, "...", ha="right", va="center", color=GREY, fontsize=13)
            ax.text(w / 2, y + 0.5, "...", ha="center", va="center", color=GREY, fontsize=13)
            ax.text(w * 1.5 + 1.2, y + 0.5, "...", ha="center", va="center", color=GREY, fontsize=13)
            continue
        ax.text(-0.4, y + 0.5, label, ha="right", va="center")
        for x0, color in ((0, K), (w + 1.2, V)):
            for j in range(w):
                ax.add_patch(Rectangle((x0 + j, y), 1, 1, facecolor=_tint(color, 0.35 + 0.5 * ((j * 7 + r * 3) % 5) / 4), edgecolor="white", lw=1.2))
    ax.text(w / 2, -0.25, "KEYS: one column per token", ha="center", va="bottom", color=K, fontweight="bold")
    ax.text(w * 1.5 + 1.2, -0.25, "VALUES: one column per token", ha="center", va="bottom", color=V, fontweight="bold")
    yb = shown_layers * 1.25 + 0.1
    ax.annotate("", xy=(w, yb), xytext=(0, yb), arrowprops=dict(arrowstyle="<->", color=GREY))
    ax.text(w / 2, yb + 0.15, f"grows by one column with every token   (now {tokens})", ha="center", va="top", color=GREY, fontsize=9)
    ax.text(2 * w + 1.6, shown_layers * 1.25 / 2 - 0.1, f"each cell stands for\n{tag_sets} tag sets × {numbers} numbers\n= {tag_sets * numbers} numbers", ha="left", va="center", fontsize=9)
    ax.set_xlim(-2.6, 2 * w + 7.5)
    ax.set_ylim(yb + 0.9, -0.9)
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title)
    plt.show()


def show_prefix(rows, labels, width=26):
    """Requests as rows of tokens. A row can reuse the cache only up to the first token that differs from the row above it.

    rows: list of lists of short strings (the 'tokens'); labels: one caption per row.
    """
    def box(t):                                                # a token box is as wide as its text needs
        return max(1.3, 0.36 * len(t) + 0.9)

    longest = max(sum(box(t) for t in r[:width]) for r in rows)
    fig, ax = plt.subplots(figsize=(12.5, 0.62 * len(rows) + 1.0))
    for r, row in enumerate(rows):
        same = 0
        if r > 0:
            ref = rows[0]
            while same < min(len(row), len(ref)) and row[same] == ref[same]:
                same += 1
        x = 0.0
        for j, t in enumerate(row[:width]):
            reused = r > 0 and j < same
            w = box(t)
            ax.add_patch(Rectangle((x, r * 1.5), w - 0.1, 0.95, facecolor=_tint(OUT, 0.35) if reused else _tint(WORK, 0.45 if r > 0 else 0.18), edgecolor="white"))
            ax.text(x + (w - 0.1) / 2, r * 1.5 + 0.475, t, ha="center", va="center", fontsize=7.5, color=INK)
            x += w
        note = "all worked out, then stored" if r == 0 else f"{same} of {len(row)} from the cache"
        ax.text(-0.4, r * 1.5 + 0.475, labels[r], ha="right", va="center", fontweight="bold", fontsize=9)
        ax.text(x + 0.4, r * 1.5 + 0.475, note, ha="left", va="center", color=GREY, fontsize=9)
    ax.set_xlim(-9.5, longest + 11.5)
    ax.set_ylim(len(rows) * 1.5, -0.3)
    ax.set_aspect("equal")
    ax.axis("off")
    plt.show()


def show_memory(models, max_tokens=128_000, gpus=((24, "a 24 GB card"), (80, "an 80 GB card")), users=1):
    """Cache size against the length of the conversation. models: {name: bytes per token}."""
    x = np.linspace(0, max_tokens, 200)
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    shades = ["#a9cfd5", "#3a9aa8", "#1c5560", "#0d2d33", "#000000"]     # light to dark: blue, orange and purple stay reserved for Q, K and V
    for (name, per_token), color in zip(models.items(), shades):
        ax.plot(x, users * per_token * x / 2**30, lw=2.2, color=color, label=name)
    for gb, label in gpus:
        ax.axhline(gb, color=GREY, lw=1, ls="--")
        ax.text(max_tokens * 0.005, gb, f" {label}", va="bottom", color=GREY, fontsize=8.5)
    ax.set_xlabel("tokens in the conversation")
    ax.set_ylabel("GiB of cache")
    ax.set_title(f"The cache of {'one conversation' if users == 1 else str(users) + ' conversations at once'}")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{int(v / 1000)}k"))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    plt.tight_layout()
    plt.show()
