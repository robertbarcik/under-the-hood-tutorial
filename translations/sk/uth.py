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


def show_data_and_model(tokens=("The", "cat", "sat")):
    """Data and model: the guests arrive with the text, the three tables of learned numbers were already waiting.

    A sketch, not a calculation: the shades of the cells mean nothing.
    """
    from matplotlib.patches import FancyBboxPatch
    rng = np.random.default_rng(7)
    n = len(tokens)
    c = 0.36                                                          # one small cell
    x_state, n_state = 1.25, 9                                        # the list a guest arrives with
    box0, box1 = 5.7, 10.5                                            # the model
    x_out, n_out, gap = 11.7, 4, 0.5                                  # the three lists that come out
    fig, ax = plt.subplots(figsize=(10.2, 0.62 * n + 2.5))

    def strip(x, y, k, color, lo=0.12):
        for j, t in enumerate(rng.random(k)):
            ax.add_patch(Rectangle((x + j * c, y - c / 2), c, c, facecolor=_tint(color, lo + 0.75 * t), edgecolor="white", lw=1.0))

    def arrow(x0, x1, y):
        ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=9, lw=1.0, color=GREY))

    ax.add_patch(FancyBboxPatch((box0, 0.45), box1 - box0, n + 0.1, boxstyle="round,pad=0.02,rounding_size=0.18",
                                facecolor="#f3f3f3", edgecolor=INK, lw=1.6))
    out_x = [x_out + i * (n_out * c + gap) for i in range(3)]
    for i, t in enumerate(tokens):
        y = 1.0 + i
        ax.add_patch(plt.Circle((0.45, y), 0.38, facecolor="white", edgecolor=INK, lw=1.3))
        ax.text(0.45, y, t, ha="center", va="center", fontweight="bold", fontsize=9)
        strip(x_state, y, n_state, WORK)
        arrow(x_state + n_state * c + 0.12, box0 - 0.08, y)
        arrow(box1 + 0.1, x_out - 0.12, y)
        for x, color in zip(out_x, (Q, K, V)):
            strip(x, y, n_out, color, lo=0.2)
    # the three tables inside the model
    rows_t, cols_t, s = 4, 6, 0.2
    names = (("question", Q), ("name tag", K), ("content", V))
    y_t = 0.45 + (n + 0.1) / 2 - rows_t * s / 2 - 0.22
    for i, (name, color) in enumerate(names):
        x_t = box0 + 0.45 + i * 1.5
        for r in range(rows_t):
            for k in range(cols_t):
                ax.add_patch(Rectangle((x_t + k * s, y_t + r * s), s, s, facecolor=_tint(color, 0.15 + 0.7 * rng.random()), edgecolor="white", lw=0.6))
        ax.text(x_t + cols_t * s / 2, y_t + rows_t * s + 0.12, f"{name}\ntable", ha="center", va="top", color=color, fontsize=8.5, fontweight="bold")
        ax.text(out_x[i] + n_out * c / 2, 0.42, name, ha="center", va="bottom", color=color, fontsize=9, fontweight="bold")
    # the three zones
    left_mid, box_mid, right_mid = (0.07 + x_state + n_state * c) / 2, (box0 + box1) / 2, (out_x[0] + out_x[2] + n_out * c) / 2
    for x, head, sub in ((left_mid, "DATA", "arrives with the text"), (box_mid, "THE MODEL", "was already waiting"), (right_mid, "DATA", "made fresh for this text")):
        ax.text(x, -0.55, head, ha="center", va="center", fontsize=11, fontweight="bold", color=INK)
        ax.text(x, -0.12, sub, ha="center", va="center", fontsize=9, color=INK)
    foot = n + 0.95
    ax.text(left_mid, foot, "every guest arrives\nas one list of numbers", ha="center", va="top", fontsize=8.5, color=GREY)
    ax.text(box_mid, foot, "three tables of learned numbers (weights)\nset by training, the same for every text", ha="center", va="top", fontsize=8.5, color=GREY)
    ax.text(right_mid, foot, "three lists for every guest,\ndifferent for every text", ha="center", va="top", fontsize=8.5, color=GREY)
    ax.set_xlim(-0.1, out_x[2] + n_out * c + 0.15)
    ax.set_ylim(n + 1.85, -0.9)
    ax.set_aspect("equal")
    ax.axis("off")
    plt.show()


def show_mix(tokens, shares, Vm, dims_v=None, asker=None):
    """The deal: every guest's content, weighted by how much the asker listens, added into one row."""
    Vm = np.asarray(Vm, float)
    n, d = Vm.shape
    shares = np.asarray(shares, float)[:n]
    out = shares @ Vm
    fig, ax = plt.subplots(figsize=(0.8 * d + 6.2, 0.5 * n + 2.2))
    vmax = np.abs(Vm).max()
    _cells(ax, shares.reshape(-1, 1), K, fmt="{:.0%}", vmax=1.0, x0=0)
    _cells(ax, Vm, V, vmax=vmax, x0=2.2)
    _cells(ax, out.reshape(1, -1), OUT, vmax=vmax, x0=2.2, y0=n + 0.9, fmt="{:.2f}")
    for i, t in enumerate(tokens[:n]):
        ax.text(-0.25, i + 0.5, t, ha="right", va="center")
        ax.text(1.6, i + 0.5, "×", ha="center", va="center", color=GREY, fontsize=11)
    for j, c in enumerate(dims_v or []):
        ax.text(2.2 + j + 0.5, -0.15, c, ha="center", va="bottom", fontsize=8.5)
    ax.text(0.5, -0.15, "share", ha="center", va="bottom", fontsize=8.5, color=K)
    ax.text(2.2 + d / 2, n + 0.45, "↓  added up, column by column", ha="center", va="center", color=GREY)
    ax.text(2.0, n + 1.4, f"what '{tokens[asker if asker is not None else n - 1]}' takes away", ha="right", va="center", color=OUT, fontweight="bold")
    ax.set_xlim(-4.4, 2.2 + d + 0.3)
    ax.set_ylim(n + 2.1, -0.75)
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
