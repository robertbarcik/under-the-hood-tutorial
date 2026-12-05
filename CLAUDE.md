# under-the-hood-tutorial — notebooks for "Under the Hood of GenAI"

Public student repo (since 2026-12-05). The Skillmea course "Pod kapotou GenAI" is slides-only and has
no maths; these notebooks are the optional deeper layer for technical audiences and live trainings.
Not in the Drive mapping, no translations and no Skillmea tab yet (nothing here is filmed).

## Layout

| File | Built by |
|---|---|
| `1_KV_Cache.ipynb` | `training-ops/filming/under-the-hood/build/build_kv_cache_nb.py` (nbkit from the vector-databases builders) |
| `uth.py` | hand-written here; this file IS the source |

**Change the notebook in its builder, rebuild, re-execute.** A hand edit of the .ipynb is lost at the
next build. Sources and checked facts (prices, quotes, model configurations, Robert's own wording of
the cocktail party): `training-ops/filming/under-the-hood/sources/`.

## Conventions

- **The story is Robert's cocktail party** (course chapter 3: guest = token, shouted question = query,
  name tag = key, what the guest says = value, "the deal"). Keep its vocabulary; the sentence is
  "The cat sat on the couch". The audience has only a vague memory of linear algebra: every table of
  numbers is drawn, the dot product is "multiply position by position, add up".
- **Fixed colours in every picture** (`uth.py`): blue = query, orange = key, purple = value,
  teal = results and the cache. Never use the three role colours for anything else.
- `uth.py` is fetched from GitHub raw in Colab, so a change to it works in Colab only after a push.
- `uth.forward` / `layer_kv` hide the transformers rename `past_key_values` → `cache` (5.24). Do not
  pin transformers in the notebook: Colab's preinstalled version is used.
- The model is `HuggingFaceTB/SmolLM2-135M`, loaded with `attn_implementation="eager"` (needed for
  the attention table) and `.float()` (its default bfloat16 is slow on CPU).
- Part 5 calls `gpt-6-luna` (key cell as in the other course repos: `colab_secret` / `get_key`). The
  manual in that cell starts with a random edition number so the first request of every run misses
  the cache. Observed 2026-12-05: text appended to the END of the same system message also gave zero
  cached tokens, so the "good" variant puts the changing text into the user message.
- Prices and retention times in the table are dated in the notebook (5 Dec 2026). After a re-run
  check them against the price lists linked at its end; nothing in the code depends on them except
  the agent cost example.
- Classroom voice rules: `ADK-tutorial/CLAUDE.md`. No em-dashes.

## Refresh outputs

```
set -a; . ~/.config/training-ops/vector_databases.env; set +a
<vector_databases-tutorial>/.venv/bin/python <training-ops>/filming/under-the-hood/build/build_kv_cache_nb.py
<vector_databases-tutorial>/.venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 1_KV_Cache.ipynb
```

Then read every "What just happened?" against its output (timings, cached-token counts and the
"how many tokens stay the same" lines of the bit experiment vary a little from run to run; the prose
names no exact figures for them), look at every picture, grep for local paths and keys, and delete
`__pycache__/`.
