# Self-review: is the research going in the right direction? (2026-11-13, 09:45 UTC)

A reviewer-style audit of the project after the first ~20 finished jobs. Each point gives a verdict and the action taken.

## Verdict
**Yes, with a corrected emphasis.** The measurement framework is sound and gives clear, honest findings. The original headline, "masking studies are confounded by mask artifacts", is **only partly true**. Artifacts matter for some models (SmolVLM2), not for most. The paper must not oversell it. Its value is that the twin *tells you which case you are in* at the cost of one extra forward pass. The strongest contributions are now:

1. **Accuracy ≠ evidence use.** Large, robust gaps (GQA: 41% of correct answers grounded). The most accurate models are not the most grounded.
2. **Operator leakage.** Masking methods disagree because they erase differently, not because of artifacts. Blank-image priors are arbitrary (p(yes) .06–.82). This is new and useful to the community.
3. **MATCH**, *if* it improves grounding without a large accuracy cost. Not yet shown on balanced data.

## What a reviewer would attack, and our status

| # | Concern | Evidence so far | Action |
|---|---|---|---|
| 1 | "Twin rarely changes anything, so why is it needed?" | Artifact ≤2.4% flips for 6/7 models; 14% for SmolVLM2 | Test whether artifacts grow as models shrink (SmolVLM 256M/500M queued). Test the artifact model under all 5 operators (queued). Test whether counterfactual training with unmatched controls (cfunk) *creates* artifacts (training, eval queued). |
| 2 | "Twin exchangeability may fail (near twins clip context)" | Artifact vs twin distance: max \|ρ\| = 0.145 over 9 model/dataset pairs; near twins give slightly larger artifacts | Reported as a robustness check, with a limitation (`11_twin_robust.py`). |
| 3 | "Why K=3 twins?" | SD(DiD) at K=3 vs K=1 ratio 0.987–1.002: twin noise is negligible next to the evidence side | Recommend K=1 in practice: one extra forward pass. Paper updated. |
| 4 | "Operator invariance (original Corollary 1) is falsified" | Yes: DiD varies 1.0–1.65 nats across operators with artifact ≈0 | Theory generalised with erasure efficiency η_o; new falsifiable *ranking* prediction (Cor. 1ii). Multi-model operator runs queued (Qwen2.5-VL-3B/7B, SmolVLM2, Qwen3-VL-8B, InternVL3-8B). |
| 5 | "MATCH may trade accuracy for 'grounding'" | v0 (55/45 yes-skewed data): ECA +13 pts but accuracy −8 pts | Balanced data; dev-only sweep over (m, λ_D, λ_T); report an accuracy–ECA Pareto plot plus GQA test-dev and full POPE. MATCH is only claimed if it is Pareto-better than SFT/Mask-Aug/CF-Unknown. |
| 6 | "SFT collapse on POPE is a data artifact" | v0 SFT said "yes" to 92.5% of no-items; train set was 55/45 | Rebuilt an exactly balanced train set; v0 results archived, not used. |
| 7 | "Evidence-necessary filter (gold ≠ 'no') is ad hoc" | Needed: removing evidence of a negative answer is undefined | Keep it, state it clearly, also report the 'all items' numbers (already computed). |
| 8 | "Item filtering (1–40% area, twins must exist) biases the sample" | Not yet quantified | TODO: report the fraction of candidate questions kept and the area distribution. |
| 9 | "Self-grounded abstention: does it beat max-prob?" | Not yet run | Prioritised (`gqa_dev/gqa_eval self` for Qwen2.5-VL-3B at the front of the queue). If it does not beat MSP, report it as a negative result and shrink the section. |
| 10 | Compute and deadline (29 Nov) | ~20 GPU-h of queue left; InternVL rerun after tiling fix | On track; LLaVA-OV kept only for main probes. |

## Go / no-go criteria for the final framing
- If cfunk-trained models show twin flips well above the base model while MATCH does not → **lead with training-induced artifacts** (strongest story).
- If MATCH is not Pareto-better on dev → present MATCH as a diagnostic training probe, and make the measurement and leakage findings the main contribution.
- If artifacts grow as model size shrinks (256M > 500M > 2B) → add a scaling plot to the "model-dependent artifacts" section.

## Update 2026-11-13 14:00 UTC: go/no-go outcome
- **Go: lead with training-induced artifacts.** CF-Unknown (DeFacto-style, unmatched random-box controls) on GQA (2304/3000): naive ECA .299 → .554, but twin-corrected ECA only .276 → .362; fragile 2.9% → 20.2%; artifact +.010 → +.178; accuracy .672 → .623. The twin exposes a learned mask detector.
- MATCH m2/λD .25/λT 1: no artifact (−.000), fragile halved on dev, but ECA .255 vs base .279 on dev → too weak. Queued λD = 1.0 (m2d1t1) with priority; SFT (the fair same-budget control) next on GPU2.
- Corollary 1(ii) ranking test, 3 models on POPE: cross-model SD of log operator ratios, DiD .049 vs naive .067 → supports leakage being an operator property.

## Update 2026-11-13 17:20 UTC: MATCH works on balanced data
Dev split (GQA, Qwen2.5-VL-3B): MATCH m=2, λD=.5, λT=.5 reaches acc .722 (base .709), ECA .473 (base .279), fragile 4.8%, artifact .041. CF-Unknown on dev (partial): ECA .397, fragile 20.5%, artifact .197. MATCH is Pareto-better than base on dev, so it is claimed if test confirms. The test evaluation is queued with priority; the remaining sweep configs (λD=1.0, m=1) still compete on dev.

## Update 2026-11-14 12:40 UTC: final paper pass
- Every experiment is complete except Mask-Aug on GQA test-dev, which runs as 6 GPU shards and is auto-merged by `code/merge_shards.sh`.
- Related work now cites only peer-reviewed venues. arXiv-only works (DeFacto, SIEVES, CSGR, ViLP, …) were removed or replaced (CRG ECCV'24, OPERA/HallusionBench/V* CVPR'24, BLINK ECCV'24). arXiv remains only for the technical reports of the evaluated models, cited in the setup.
- The dev-selected MATCH (λD=1, λT=1) on test: acc .672 (= base), ECA .463 (base .276), fragile 6.5%, POPE 86.9. MATCH without the twin term: ECA .153, fragile 50%, so the twin term is essential.
- Accuracy vs grounded share: Spearman ρ=−0.79 (POPE, 11 models, p=.004); ρ=−0.78 (GQA, 8 models ≥2B, p=.02).
- Grounding audit: the twin beats the naive self-test only on the shortcut model (.751 vs .575); they are equal on artifact-free models (.82–.85).
- Floats are kept inside their sections (placeins), 12 pages, and the Overleaf zip compiles standalone.
