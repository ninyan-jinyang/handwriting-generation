# handwriting-generation

Generate text as **ordered pen trajectories** in a reference writer's style, replay them as an animation,
and render them to images. A separate offline branch generates raster images directly.

> **Status.** All code paths are implemented and covered by correctness tests on tiny synthetic data
> (`tests/`). **No model has been trained and no real BRUSH data has been run through the code** in this
> repository's creation, so nothing here claims output quality. You run the training and experiments.

> **BRUSH is for non-commercial research use only.** Models trained on it inherit that question; do not
> assume commercial use is allowed. Cite: Kotani, A., Tellex, S., Tompkin, J. "Generating Handwriting via
> Decoupled Style Descriptors." ECCV, 2020. Check the dataset license in the official repo before use.

This repository is independent of `jahndan/5561-project` (not modified, no code or command shared).
All scripts use the `hw_` prefix; all paths are relative to **this repository's root**, whatever your
current directory.

## 1. Architecture in one page

```
reference samples (BRUSH crops / your iPad glyphs)       text
        │                                                  │
  StyleEncoder (points→strokes→crops→writer, attention)  ContentEncoder (embedding + BiLSTM)
        │ one style vector z                               │ one vector per character
        └──────────────┬───────────────────────────────────┘
               OnlineDecoder (autoregressive, one step = 10 ms)
                 history LSTM → text pointer (which character now?) → output LSTM
                 → mixture-density (dx, dy) + pen state {down, stroke end, text end} + pressure
        └→ trajectory.json ─→ conventional renderer / animation / differentiable renderer
```
Key decisions (details and reasons in [docs/design.md](docs/design.md)):

* **Style and content are separate.** The style vector is a bottleneck built from *other* samples of the
  writer, never the target. During training, references are random single-character or word crops cut
  from BRUSH via its character alignment, so they look like your single-character iPad samples.
* **`eos` is not end of text.** BRUSH `eos` marks the end of a *stroke*. The decoder has three pen states:
  0 pen down, 1 stroke end, 2 end of the whole text. State 2 is only allowed once every character was attended.
* **The alignment matrix is supervision, not output.** It trains the pointer (which character each point
  belongs to, including delayed i-dots and t-bars). The model generates trajectories; generation constrains
  the pointer so it cannot skip ahead of the next non-space character.
* **Continuous writing.** The decoder writes whole lines, so transitions between letters come from BRUSH
  sequences, not from pasting glyphs. Long text is wrapped into lines of `generate.line_chars`.
* **Timing is separate from geometry** (`models/timing.py`). Observed / resampled / predicted / default
  timing are labelled in each output (see §10).
* **Two unrelated renderers**: a drawing-app brush engine and the differentiable renderer of arXiv:2608.03198.
* **Offline branch** (`hw_train_offline.py`) is its own decoder (conditional flow-matching U-Net) with its own
  image style encoder. It never rasterises the online output. Training pairs are BRUSH lines rendered once and cached.

## 2. Repository layout

```
configs/hw_default.yaml     every setting (unknown keys are rejected)
scripts/hw_*.py             the 8 commands (uv, PEP 723 inline dependencies)
src/handwriting/            data/ models/ rendering/ animation/ training/ utils/ + generation.py
data/BRUSH/  data/personal/ your downloads (git-ignored, never modified)
work/  checkpoints/  results/  logs/   all outputs (git-ignored)
tests/  docs/
```

## 3. Setup

Install [uv](https://docs.astral.sh/uv/). Nothing else: each script declares its own dependencies and `uv`
builds an isolated environment on first run. Developed and tested with Python 3.12.x, PyTorch 2.15,
NumPy 2.5, Pillow 13 (scripts require Python ≥ 3.12, torch ≥ 2.6, numpy ≥ 2, pillow ≥ 10). Not tested on
Python 3.14 / torch 2.14. CPU works; CUDA is used automatically when present (`--device cpu|cuda|auto`).
No Apple-specific dependency. Matplotlib/OpenCV are not needed.

Run every command **from the repository root** (paths resolve against the root regardless):

```bash
uv run scripts/hw_<name>.py --help
```

## 4. Getting the data (once)

**BRUSH.** Follow the download link in the README of https://github.com/brownvc/decoupled-style-descriptors
(it is not in the git repo). Extract so the layout is:

```
data/BRUSH/<writer_id>/<drawing_id>        e.g. data/BRUSH/12/d3a9...
```
If your extraction has an extra level (`data/BRUSH/BRUSH/...`), pass `--brush-dir data/BRUSH/BRUSH`.
Files ending `_resample20`/`_resample25` are ignored on purpose (they discard timing). Each file is a
pickle `[sentence, drawing (N,3: x,y,eos), label (N,M one-hot)]`. Pickle can execute code, so the importer
uses an allow-list unpickler that only rebuilds NumPy arrays and refuses anything else; still, use only the
official download.

**Your iPad JSON.** Copy exports (format 1.0, as in your `Nina_all.json`) to `data/personal/*.json`. No
conversion needed. Coordinates are kept unclipped, `null` sensors stay missing (never 0), stroke order is kept.

## 5. Inspect, then prepare (cached)

```bash
uv run scripts/hw_inspect_data.py                 # read-only validation + statistics; add --strict to fail on rejects
uv run scripts/hw_prepare_brush.py                # once: work/brush/writers/*.npz, splits.json, rejected.json
uv run scripts/hw_prepare_personal.py             # once: work/personal/records.npz
```
**Cache behaviour.** Each output stores a fingerprint of its source files (path, size, mtime) and the
preprocessing settings. Valid caches are reused (the log says `reused`); missing or stale ones are rebuilt;
`--force` rebuilds everything. BRUSH is cached per writer. Splits are writer-disjoint (80/10/10 by default,
seeded) and are rebuilt, with a warning, only if the writer set or split settings change. Rejected samples
are logged and saved to `work/brush/rejected.json`; nothing is dropped silently. Caches are `.npz` + JSON
(no pickle).

Normalisation (both sources, so they are comparable): x starts at 0; y = 0 on the writer's baseline, y grows
downward; **1 unit = the writer's median cap height** (estimated from the known characters). Personal canvases
use their CSS width/height to restore aspect. Personal strokes are linearly resampled to the 10 ms grid;
the untouched raw values are kept alongside.

### Known issue in the iPad exports: replayed timestamp blocks

Investigated on `Nina_all.json` (1,360 samples). In **every** sample, groups of ~4 coalesced pen events (~240 Hz)
are written into the JSON twice in a row, bit-identical in all nine fields, so `t_ms` jumps back ~13 ms at each
repeat (47.9% of all points are such replays). `t_ms` is **one timeline per sample**, not per stroke
(`duration_ms` equals the last timestamp in every sample; strokes never overlap in time). The duplicates are in
the file itself; the file cannot show whether the collection code or the export wrote them, so check the page's
pointer-event handlers (a handler recording coalesced events twice would produce exactly this).

Handling (`preprocess.personal_timestamps`, default `replay_dedup`):
* `raw` in the cache keeps **every** original row, original order and original (decreasing) timestamps;
  `raw_keep` marks the rows used for training.
* A row leaves the training view only if it is an exact replay (all fields equal) of the block right before it,
  or an exact duplicate of the previous row (equal timestamps are allowed in the file; the training view needs
  distinct times). Anything else that goes backwards **rejects the sample** with the reason logged. `strict`
  rejects every decrease.
* Every prepare/inspect run logs the anomaly counts; `hw_inspect_data.py` also re-reads the JSON and verifies
  that `raw` equals it exactly (it caught a real bug: the old resampler cut off up to 5 ms at each stroke end;
  strokes now always end on their true last sample, so the last 10 ms step may be shorter).

## 6. Train the online model (resumable)

```bash
uv run scripts/hw_train_online.py                                 # pretrain on BRUSH -> checkpoints/online/pretrain/
uv run scripts/hw_train_online.py --resume                        # continue after an interruption
uv run scripts/hw_train_online.py --stage adapt --init checkpoints/online/pretrain/best.pt
```
Useful options: `--run-name`, `--device`, `--force` (overwrite a run of the same name), `--set train.batch_size=8`
(any config key). A run directory is never overwritten without `--resume` or `--force`.
Per run you get `last.pt`, `best.pt` (lowest validation loss on **unseen writers**) and `metrics.jsonl`
(loss parts, learning rate, elapsed seconds, peak CUDA memory) plus a log in `logs/`.

`--stage adapt` fine-tunes only `adapt.trainable` (default: output head, pressure head, style projection)
at a low learning rate on your characters, into a *new* run directory; it never touches the pretrained
checkpoint. Its validation split is held-out samples of one writer, not a writer-generalisation test.
Adaptation is optional: conditioning on your references (below) needs no training at all.

Optional extra loss: `--set train.render_loss_weight=0.1` adds a differentiable-renderer loss (§9).

## 7. Generate

```bash
# Online trajectories from your iPad samples (style) and a text (content)
uv run scripts/hw_generate.py --checkpoint checkpoints/online/pretrain/best.pt \
    --reference data/personal/Nina_all.json --text "Hello world" --name hello

# Style from a BRUSH writer; text from a file; neater/less varied output with a higher --bias
uv run scripts/hw_generate.py --checkpoint checkpoints/online/pretrain/best.pt \
    --writer brush:12 --text-file my_text.txt --bias 2 --name brush12

# Offline raster model (style: your samples rendered, or your own images)
uv run scripts/hw_generate.py --mode offline --checkpoint checkpoints/offline/default/best.pt \
    --reference data/personal/Nina_all.json --text "Hello world" --name hello_off
uv run scripts/hw_generate.py --mode offline --checkpoint checkpoints/offline/default/best.pt \
    --reference-image scan1.png scan2.png --text "Hello world" --name hello_scan
```
Reference samples: `--reference` takes one or more iPad JSON files of **one** writer (up to `--num-refs`
random samples are used; characters need not match the text). Text: `--text` or `--text-file`
(newlines kept; lines wrap at `generate.line_chars`). Supported characters are in `data/charset.py`
(typographic quotes/dashes are folded to ASCII). Output: `results/<name>/trajectory.json` (+ `preview.png`)
or `results/<name>/offline.png`; an existing result needs `--force`.

**Text correctness is not guaranteed.** The trajectory file reports per line `coverage_ok`: whether the
pointer visited every non-space character. That means each character was *attended*, not that it is legible.
Failing lines are retried (`generate.attempts`) and flagged. Characters rare in training trigger a warning.
No handwriting recogniser is included yet.

## 8. Render and animate (repeatable)

```bash
uv run scripts/hw_render.py  --input results/hello/trajectory.json --output results/hello/pen.png
uv run scripts/hw_render.py  --input results/hello/trajectory.json --tool pencil --texture 0.6 --output results/hello/pencil.png --force
uv run scripts/hw_render.py  --input data/personal/Nina_all.json --sample 3 --output results/ref3.png     # one of your samples
uv run scripts/hw_render.py  --input results/hello/trajectory.json --renderer differentiable --output results/hello/diff.png
uv run scripts/hw_render.py  --input results/hello/trajectory.json --renderer differentiable \
        --fit-target results/hello/diff.png --output results/hello/fit.png    # recover brush parameters by gradient descent
uv run scripts/hw_animate.py --input results/hello/trajectory.json --output results/hello/write.gif
uv run scripts/hw_animate.py --input results/hello/trajectory.json --output results/hello/write.mp4 --speed 2 --fps 30
```
`--writer brush:12 --sample 0` works instead of `--input` for BRUSH ink. Conventional tools: `pen`, `pencil`,
`marker`, `brush`, with `--width`, `--opacity`, `--pressure-size`, `--pressure-opacity`, `--color`,
`--background`, `--texture`. The animation draws the dabs in trajectory order by timestamp, pauses during
pen-up gaps, and also writes `<name>_final.png`. `--speed` and `--fps` set playback.

## 9. The two papers

Summary here, full notes in [docs/papers.md](docs/papers.md).

* **arXiv:2607.03422** (Handwriting Trajectory Recovery with Diffusion Models) recovers a pen trajectory *from
  an image* and outputs ordered (x, y, pen) points. It does **not** estimate timing, so it is not used for timing
  and is **not implemented**. Possible future use: turn photos of handwriting into trajectory references.
* **arXiv:2608.03198** (OnOff) provides the differentiable brush renderer implemented in
  `rendering/differentiable_renderer.py`. Its observer network, enhancer and robot parts are not implemented.
  Parts of the renderer the paper text I could retrieve did not pin down are listed in the docs as deviations.

## 10. Timing: what is observed and what is not

| Source | Within-stroke timing | Pen-up gaps |
|---|---|---|
| BRUSH | 10 ms grid made by interpolation by the dataset authors (real velocity not guaranteed) | **not recorded** |
| Your iPad JSON | observed `t_ms`, resampled to a 10 ms grid | observed |
| Generated | one point = 10 ms (**predicted** geometry) | median of your observed gaps, else a 150 ms default (**not predicted**) |

`trajectory.json["timing"]` states this for every output. Swap `models/timing.py:GapModel` for a learned model later.

## 11. Tests (correctness only, no training or benchmarking)

```bash
uv run --no-project --with pytest --with numpy --with torch --with pillow --with pyyaml --with imageio-ffmpeg \
    pytest -q
```
Covers: BRUSH parsing/shapes/eos/one-hot validation and rejection reports, safe unpickling, personal JSON
parsing (nulls, out-of-range coordinates, stroke order, bad timestamps), caches, writer-disjoint splits,
coordinate inverse, model init/forward/loss/gradients, checkpoint round-trip, constrained generation,
offline forward/sample, both renderers (including paper equations and gradient flow), animation order,
and a CLI run through every script on synthetic data.

## 12. Troubleshooting

| Symptom | Fix |
|---|---|
| `No writer folders in .../BRUSH` | extract BRUSH as in §4 or pass `--brush-dir` |
| `already has a run` | `--resume`, a new `--run-name`, or `--force` |
| BRUSH samples rejected | see `work/brush/rejected.json`; set `preprocess.brush_allow_unlabelled=true` only if rows are legitimately unlabelled |
| Out of memory | lower `train.batch_size` / `train.max_points` (long samples are skipped and counted) |
| `Unsupported characters` | see `data/charset.py` |
| Warning: characters rare in training | they were rare in BRUSH; expect poor shapes |
| Scribbles / lines don't cover the text | train longer; raise `--bias`; check `coverage_ok` |
| `Image would be ... lower --px` | reduce `--px` |
| Stale cache suspicion | `--force` on the prepare script (offline: `--rebuild-cache`) |

## 13. What works now / future work

Implemented: both importers with validation and caching, writer-disjoint splits, hierarchical style encoder,
content encoder, supervised-pointer MDN trajectory decoder, constrained generation, modular timing,
pretrain / resume / adapt, optional differentiable render loss, offline flow-matching branch, both renderers,
animation (GIF/MP4), CLI and tests.

Not implemented / future: a handwriting-recognition or CTC consistency loss (text correctness is only
checked by pointer coverage); learned pen-up timing; tilt/twist modelling (preserved in data, unused);
paper B's observer network and enhancer; paper A's image-to-trajectory recovery; adversarial or
contrastive style losses (only a writer-ID auxiliary loss exists); evaluation metrics; a real-raster
offline dataset (offline training uses BRUSH renderings only); GPU memory/speed tuning. Cursive quality
depends on what BRUSH teaches and was not evaluated.
