# MathematicalQualiaChat — Things stay put. Mental operations turn.

**2026-12-05 • A new research direction: the geometry of mental operations in a frozen pretrained language model.**

> Are representations of what we think about more geometrically stable across the workspace than representations of what we do with them?

| Relatively stationary | More strongly turning |
|---|---|
| Bird, earth, device, king | How, why, what, can |
| Butter, color, story | Calculate, analyze, decide, understand |

These are illustrative examples from the companion [MathematicalQualiaClaude workspace run](https://github.com/anttiluode/MathematicalQualiaClaude/tree/main/results_ws), not a claim that individual words are executable instructions.

## First quantitative evidence (Qwen3-1.7B)

Claude's follow-up evaluated 4,026 token directions using a 128-dimensional fit within the workspace (bands 10–12, 17–19, 24–26), with contrasts specified before the follow-up run. The measured quantity is **lap turn**: the angular discrepancy after independently aligning three layer bands around a closed geometric path. This is a static geometric statistic, not temporal rotation or a cortical wave.

| Contrast | Trained AUC | Random-init AUC | Adjusted difference (SD) |
|---|---:|---:|---:|
| Mental verbs vs physical verbs (primary) | **0.72** | 0.41 | +0.86 |
| Mental nouns vs concrete nouns | 0.78 | 0.60 | +0.64 |
| Mental nouns vs abstract nouns | 0.81 | 0.47 | +0.76 |
| Question/logic words vs plain function words | 0.91 | 0.38 | +1.79 |
| Modals vs plain function words | 0.89 | 0.58 | +1.18 |

AUC is the probability that an item from the operation category has a higher lap-turn score than one from the comparison category. All five raw contrasts survived Holm correction; the primary contrast had corrected p = 0.0006 and a bootstrap interval [+0.46,+1.28] SD after adjustment for log token ID (a **proxy**, not a direct measurement of corpus frequency) and unembedding norm. The same-architecture random-initialization control did not reproduce the pattern. These are companion-project results, not a separate replication by this repository. See the [full numerical summary](https://github.com/anttiluode/MathematicalQualiaClaude/blob/main/results_ws/ops_summary.txt) and [analysis code](https://github.com/anttiluode/MathematicalQualiaClaude/blob/main/operations.py).

### Why this is interesting

- The primary contrast compares verbs to verbs; simple noun/verb grammatical class does not explain it.
- Mental nouns also exceed non-mental abstract nouns, although abstractness and other lexical features are not fully controlled.
- Plain function words can drift considerably across layers without accumulating a large lap turn. Nontransitivity of the fitted alignment maps is distinct from overall representational change.
- The exploratory distinction within mental verbs (calculate/solve/analyze vs believe/remember/intend) suggests active operations rather than all mental vocabulary. This finer distinction is post hoc and requires a new held-out test.

The effect is promising, not established as a general law. One trained model, one random initialization, context averaging, selected token lists, frequency proxies, and the dimensionality and band choice remain limitations. A different model family is being tested; no result is claimed yet. Different significance levels in trained and random models are not themselves a formal test of a training-by-category interaction.

## From readable labels to causal functions

Prior work establishes that attention heads can transmit representations of functions ([Todd et al., Function Vectors in Large Language Models, ICLR 2024](https://arxiv.org/abs/2310.15213)) and that head-level transformations can predict different regions of human language-network activity ([Kumar et al., Nature Communications 2024](https://doi.org/10.1038/s41467-024-49173-5)). The new question here is whether **depth-dependent geometric nonclosure is specifically related to mental operations**, and whether those directions are causal rather than merely diagnostic.

A J-lens token direction is an averaged sensitivity of output to hidden activation. It is not itself proof that a word is an active thought or a function pointer. The causal target is an operation that generalizes across objects, wordings, languages and ultimately inputs without linguistic labels.

Next: replicate the geometric contrast in another model family; use matched lexical controls and independent contexts; then locate heads/MLPs that mediate actual operations, and test steering and ablation against norm-matched controls on held-out tasks. Distinguish changed output wording from changed computation. No rotation, recurrence, biological equivalence or subjective experience is required to make this test worthwhile.

## How we got here — the original silent rotation experiment

The original hypothesis was that the independently fitted J-space holonomy would predict spontaneous recurrent dynamics. It failed in both implementations: our direct hidden-state loop was strongly damped and better predicted by identity; Claude's soft-token loop entered a period-three lexical cycle that did not follow the holonomy. The reflection in the full-band fit conferred negligible benefit and is not a biological mirror. Geometry remains useful, but the static map is not a temporal process.

Our real Qwen runs are preserved: [quick.json](results/quick.json) and [first.json](results/first.json). Full run: native replay parity was exact; held-out edge cosines 0.872 / 0.921 / 0.778; largest proper fitted angle 76.9°, largest primary measured local recurrent angle 2.6°; all three projected spectra were damped (radius 0.75–0.81). Identity outperformed the holonomy for the damped dynamics. These experiments remain accessible below.

**2026-12-05 / Chat branch.** A frozen, real Qwen3-1.7B, not a toy association network, not a chatbot prompting itself. Does the geometry of its conceptual representations predict the dynamics that appear when we close a hidden-state feedback loop?

This is a test, not a claim of consciousness or cortical spiral equivalence. The comparison must be allowed to fail.

## Run on Antti's RTX 3060

With the existing CUDA PyTorch installation and cached Qwen checkpoint (Transformers 4.57.6):

```bat
git clone https://github.com/anttiluode/MathematicalQualiaChat.git
cd MathematicalQualiaChat
python3.13 experiment.py --local-files-only
```

The first-stage quick diagnostic uses fewer words, contexts and dimensions:
```bat
python3.13 experiment.py --local-files-only --words 32 --contexts 1 --dim 8 --steps 8 --warmup 3 --out results/quick.json
```

With just NumPy: `python -m unittest -v` (five numerical tests).
For geometry alone use `--geometry-only`. Defaults: 64 one-token concepts if available, 3 neutral calibration contexts, 16 dimensions, 99 shuffled controls, 3 separate test prompts, 20 silent updates. Actual runtime and peak VRAM have not been measured on the 3060. If backwards is too costly use the quick diagnostic first. No generation, no gradients of model weights, no weight updates. Keep your existing CUDA-compatible PyTorch; install NumPy/Transformers if needed.

## Hypothesis and protocol

Inspired by Gurnee et al., [Verbalizable Representations Form a Global Workspace in Language Models](https://arxiv.org/abs/2607.15495), Murphy & Brostow's cross-model geometry work, and Ye et al., [Brain-wide topographic coordination of rotating waves](https://doi.org/10.1126/science.adx1369). Also builds on Antti's [MathematicalQualiaCanditate](https://github.com/anttiluode/MathematicalQualiaCanditate), PlatonicSense, GatingAsConsciousness and PhaseDoors.

1. Sample matching token directions across three layer-input locations S=4, W=14, M=25 (zero-based). These are provisional band **samples**, not experimentally established Qwen boundaries. Compute real vector-Jacobian products through the frozen transformer: gradient of final pre-norm residual dotted with a normalized unembedding row. Average over neutral contexts at the same last source/target position. This is a restricted J-lens estimate; not the paper's corpus-wide all-position estimate.
2. Split concept labels into 75% training / 25% held-out. Build a *common* low-rank orthonormal residual basis from training lens directions only. Report projected energy and pair fit conditioning. In this basis, fit independent orthogonal Procrustes maps S→W, W→M, M→S. Reflections allowed; report determinants. All vectors are rows: H = R_SW R_WM R_MS. Report test vs identity cosines and randomized-label fits, H eigenphases and word displacement. A word with a large displacement is not a spatial spiral center.
3. **Do not use H in the feedback path.** On unseen prompts, capture native layer arguments including RoPE and attention mask, check native logits parity, then repeatedly apply layers S through the final decoder layer. Return that raw hidden residual to S via partial interpolation and optional RMS matching. Default alpha=.25, fixed anchor=0. No extra token positions and no imposed rotating schedule. This is a *single across-band loop* with intermediate observations, not yet three independently persistent loops.
4. At the initial state and after warmup, estimate the local update Jacobian by central differences in the same training-only basis, perturbing the last position. Measure all-position/out-of-subspace leakage, compare two finite-difference sizes (important with FP16), and report the spectrum. Also calculate the inferred derivative of the RMS-adapted band before explicit damping/anchor mixing.
5. Compare the measured projected update eigenphase spectrum to H, independent shuffled-edge holonomies, and the identity. Also compare polar factors in a common coordinate system, which tests orientation and not just the spectrum. The shuffled p-values are rank diagnostics, not corrected significance tests for the whole experiment. Report both epsilons and all prompts, including unfavorable results.

## Reading the results

- `geometry.edges`: held-out alignment, identity baseline, train alignment, singular ratio and determinant for each edge; `null_test_cosines` supplies the shuffled comparison.
- `geometry.angles_rad`: absolute holonomy eigenphases. A nonidentity product can arise from fit error, projection, rank deficiency or real nontransitivity. It does not establish physical curvature or dynamics.
- `geometry.word_displacement`: displacement of each projected sensory direction after the fitted loop; not a physical location.
- `dynamics[].local_jacobians`: measured matrices at two perturbation sizes, eigenvalues, spectral radius, phase and polar errors against H and identity, shuffled comparisons, leakage. A low phase mismatch alone can be trivial if both maps are near identity. Inspect identity baseline and polar error, stability across prompts and two epsilons. Large leakage means projected spectrum may not represent true full-state eigenmodes. Local eigenvalues away from a fixed point do not establish attractors.
- `trajectory`: displacement in common basis at each step; `band_lens_dots`: uncentered diagnostic lens dot products in S/W/M during each sweep. These are not calibrated probabilities or sufficient evidence of a traveling wave.
- `results/*.npz`: real lens directions, shared basis, H and null maps for independent analysis.

A rigid orthogonal rotation preserves norm; adding gain alters radius. But alignment quality measured in percentages is not a gain, and tied embedding weights alone do not prove reversed dynamics. H is an empirical predictor, not the recurrent map. A real rotating eigenmode also isn't a cortical spiral: the latter requires phase delays along an independently justified topology and causal interruption of the circuit.

## Original proposed dynamical follow-up (separate hypothesis)

Map J-space broadcast heads using per-layer lens directions and effective OV weights, measure head-specific ablation versus matched controls, add separately persistent S/W/M states and inspect ordered phase transfer. Control for reentry adapter, anchor, RMS and interpolation (including `--alpha 1`, `--no-rms` and other `--bands`). Then test memory recovery and useful delayed action; do not interpret oscillation alone as reasoning or qualia.

## Verification

NumPy unit tests and Python syntax/CLI checks passed in the build environment. Antti subsequently ran both the quick and full experiments on his RTX 3060 with real pretrained weights; the JSON records above contain the measured results.
