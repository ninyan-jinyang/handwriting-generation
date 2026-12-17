# Design notes

## Combining BRUSH and the iPad data
They differ in form (whole sentences vs single characters; no pressure/gaps vs pressure and gaps) and scale
(pixels in a 120 px strip vs square-canvas fractions). Both are mapped to the same frame (baseline = 0, cap
height = 1) using per-writer statistics from characters whose geometry is known, and both live on a 10 ms grid.
To close the content gap, BRUSH references are cut into single-character or word crops through the alignment,
so the style encoder is trained on fragments like your glyphs. Limits: single glyphs carry no information about
inter-letter spacing or joins; those come from BRUSH sentences (so personal output follows BRUSH's average
connection behaviour modulated by the style vector). Pressure is excluded from the style encoder
(BRUSH has none, so pretraining could not learn to use it); it is only a decoder head trained when personal data
provide it. Without personal training the output has no pressure.

## Style / content separation (leakage control)
References are always other samples than the target, so the target's text is unavailable via style. The
style vector is one low-dimensional vector (default 128), pooled over a *set* with attention (order
invariant, any number of references). A writer-ID auxiliary loss pushes z to carry writer identity. Not done:
adversarial content removal; a content-prediction probe on z would be the way to measure leakage.

## Decoder choices
Autoregressive MDN, not diffusion: variable length, explicit stopping, cheap sampling, and the alignment gives
exact pointer supervision. The decoder predicts relative offsets (drift-free local shape) but is also given
absolute y (baseline tendency). Training is fully vectorised because the pointer is teacher-forced with the
true alignment; the pointer head is trained to predict it, and sampling uses the predicted pointer within the
no-skip constraint. Risk: exposure bias in long lines. Mitigation not implemented: scheduled sampling.

## Style adaptation options
* *Conditioning only* (default): no weights change; zero overfitting risk; limited by the pretrained encoder.
* *Partial fine-tuning* (`--stage adapt`): small parameter set, low LR; can tune output statistics to the
  writer. Risk: with ~1.4k single characters the model can drift toward isolated-glyph behaviour (e.g. never
  joining letters), because the personal targets are one character long.
* *Full fine-tuning*: not offered by default (forgetting, overfitting).
Not implemented: contrastive style loss, stroke-level style reconstruction.

## Online/offline sharing
Separate decoders; separate image style encoder (its input is pixels); the content encoder class is shared and
may be initialised from an online checkpoint (`--init-content`) but is trained separately. Sharing the
style encoder across modalities was not attempted: it would require a common input representation and risks
the raster objective interfering with trajectory features.

## Offline model
Width predictor (targets from the alignment) + length regulator + conditional rectified-flow U-Net. Chosen over
a deterministic regressor because regression to the mean blurs glyphs. Training lines are BRUSH renderings
(also how paper B builds its paired data), so no second dataset or license is introduced. IAM and other raster
sets were not adopted: their role is not justified yet.

## Differentiable renderer as a loss
Paper B uses the renderer to train its observer, not to train a generator. Here it can optionally supervise
the trajectory model (`train.render_loss_weight`): the loss renders (true previous point + expected offset)
for one sample per batch and compares it with the render of the true points. Expected offsets are blurred by the
mixture mean and speed-derived pressure depends on point spacing, so this is a weak, local auxiliary signal,
off by default, and unvalidated. `--fit-target` shows gradient flow into the brush parameters.
