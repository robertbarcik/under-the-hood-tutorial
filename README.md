# Under the hood of GenAI: notebooks

Hands-on companions to the course *Under the Hood of GenAI*. The course explains how language models work without any maths. These notebooks go one step deeper for people who want to see the mechanism run: a little code, many pictures, and no more linear algebra than multiplying and adding.

| Notebook | What it shows | You need |
|---|---|---|
| [1 · Attention and the KV cache](1_KV_Cache.ipynb) | A map of what is in the file of a model, what is calculated for your text and what is kept. Attention as the cocktail party, this time with numbers. Why a model that writes token by token does not have to re-read everything, what it keeps instead (the KV cache), how big that gets, what providers charge for it (prompt caching), what the labs do to shrink it, and what all this means for the way you build prompts and agents. | An OpenAI API key for part 5 only. Parts 1 to 4 and 6 run without any key. |

## Three ways to read it

- **On paper.** [`1_KV_Cache_booklet.pdf`](1_KV_Cache_booklet.pdf) is the notebook as a booklet to print (A4): the whole explanation with its pictures, only the code that teaches something, 18 pencil exercises and a page of answers. It is set for printing on both sides with the binding on the left.
- **In the browser.** The same text as a web page: <https://publications.barcik.training/kv-cache/>
- **As a notebook.** Run it, change the numbers, break it. See below.

## Run it

**Colab:** open the notebook and use the badge at its top. Nothing to install. A GPU is not needed.

**Local:**

```bash
pip install -r requirements.txt
jupyter lab
```

The notebook downloads a small open model on first run (SmolLM2-135M, 270 MB, Apache 2.0). It runs on a laptop CPU in about a minute.

## Files

| File | What it is |
|---|---|
| `1_KV_Cache.ipynb` | the notebook, saved with its outputs so you can read it without running it |
| `1_KV_Cache_booklet.pdf` | the notebook as a booklet to print, with pencil exercises and answers |
| `uth.py` | the drawing helpers the notebook uses, and three small functions that read a model's cache |
| `requirements.txt` | what to install locally |

Prices and product details in the notebook were read on 5 and 10 December 2026. They change often: take the pattern, check the digits.

## Translations

Czech and Slovak editions of the notebook and of the booklet are in [`translations/cs`](translations/cs) and [`translations/sk`](translations/sk). Only the explanations and the code comments are translated. The code, the outputs and the labels inside the pictures stay English.
