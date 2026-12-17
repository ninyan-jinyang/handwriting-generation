# Papers

Both papers were read via arXiv's HTML/text. The renderer appendix was only partially retrievable (the
fetch tool hit a rate limit), so items marked "not in retrieved text" are my choices, not the paper's. Verify
against the PDF before citing any numbers.

## arXiv:2607.03422, Handwriting Trajectory Recovery with Diffusion Models
Task: given an offline handwriting *image*, recover the ordered online trajectory with a conditional diffusion
model; outputs are ordered points with pen/stroke information. It does not predict time stamps or velocity.
Relevance: none for timing, and neither BRUSH nor the iPad JSON need recovery. It could later convert scans of
handwriting into reference trajectories. Not implemented. Its observation that preserving spatial structure of
the conditioning image matters is the reason to keep fragment-level (not whole-image) style inputs in mind.

## arXiv:2608.03198, Bridging Online and Offline Handwriting via Differentiable Physical Rendering (OnOff)
Differentiable brush renderer R: trajectory + brush parameters
theta = {w_base, k_spread, rho_ink, sigma_sharp, p_min, p_max} → image. Datasets lack pressure, so a pressure
proxy comes from stroke-wise normalised speed (slower = harder), smoothed exponentially (Eq. 4, beta in (0,1)).
Width w_t grows with pressure; each segment contributes a footprint K = max(0, 1 − d̂^γ), d̂ = distance to the
segment divided by half-width, γ = γ_min + λ(1 − σ_sharp) (Eq. 7; γ ≈ 2 soft … ≈ 10 sharp); ink density from rho_ink and
pressure; pen-lift segments are masked; segments are combined by a max ("union") and composited over paper.
Everything is differentiable in points and theta. The paper also trains an observer network (predicts theta
from an image), an enhancer, and drives a robot arm.

Implemented (`rendering/differentiable_renderer.py`): the renderer. Choices not in the retrieved text:
γ_min = 2, λ = 8 (inferred from the stated 2…10 range); ṽ = v / max v within the stroke; pressure proxy
linear in (1 − ṽ) between p_min and p_max; smoothing restarts per stroke with beta = 0.3; ink opacity
1 − exp(−rho_ink · p); max-union over segments; physical ranges for theta and tool presets (mine); widths in
output pixels, scaled by px/24. Input must be uniformly spaced in time. Not implemented: the observer, the enhancer,
robot export. `--fit-target` is plain gradient descent on theta, a stand-in for the observer.
