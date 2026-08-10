# Code release — "When Does Consensus Mean Correctness?"

[![arXiv](https://img.shields.io/badge/arXiv-2608.05670-b31b1b.svg)](https://arxiv.org/abs/2608.05670)

Code accompanying the paper "When Does Consensus Mean Correctness? Measuring
the Agreement–Accuracy Coupling with Semantics-Preserving Re-Rendering." This
is the generator, inference/scoring harness, and every analysis script that
backs a number, table, or figure in the paper.

Per the paper's Ethics Statement, this code is released under the **MIT
license**; the RENDEQ data (generated instances, manifests, rendered images)
is released separately under **CC-BY-4.0** and is not included here — see
"What is not included" below.

## Quick start

```bash
pip install -r requirements.txt          # generator + metrics, no GPU needed
python rendeq_generator.py               # self-check: "0 bad: OK"
python rendeq_generator.py --render      # render a sample set to ./_rendeq_smoke/
python rendeq_generator.py --build OUT --K 8   # build a full dataset
```

The generator has no GPU dependency. Running inference (`rendereq_infer.py`)
needs a GPU and the packages commented out at the bottom of
`requirements.txt` (torch, vllm or transformers, flash-attn, qwen-vl-utils).

## Pipeline, in order

1. **Generate.** `rendeq_generator.py` builds a render-equivalence set: data,
   question, exact answer, exact intermediate reads, and `K` renderings under
   independently-sampled styles (Section 5 / RENDEQ in the paper).
2. **Infer.** `rendereq_infer.py` queries a VLM on every rendering. The
   generator's own answer field is never passed to the model — enforced
   structurally, not just by convention.
3. **Baseline.** `rendereq_baselines.py` computes B1–B5 (token log-probability,
   verbalized confidence, self-consistency, the consistency signal of Khan &
   Fu 2024, and a prompt ensemble) from the same model outputs.
4. **Score.** `score_predictions.py` is the *only* script that loads the
   answer key. It computes REA, RM, single-render accuracy, and the full
   comparison table against baselines.
5. **Analyze.** Everything else (below) turns scored/baseline files into the
   specific numbers, tables, and figures in the paper.

## Files

### Core artifact (no GPU)

| File | What it does |
|---|---|
| `rendeq_generator.py` | The RENDEQ generator. Produces `(D, q, a*, {r_j}, {(θ_i, x_i)})` tuples: data, question, exact answer, exact intermediate reads, and `K` renderings with logged style configs. Matplotlib always available; plotly+kaleido optional (second plotting-library style level). |
| `rendereq_metrics.py` | REA (modal and pairwise), RM, RFR, RER, AUROC, risk–coverage, ECE, McNemar's test, and the cluster-bootstrap routines (`cluster_bootstrap_auroc_diff`, `cluster_bootstrap_mean_diff`) used for essentially every confidence interval in the paper. |

### Inference and baselines (GPU)

| File | What it does |
|---|---|
| `rendereq_infer.py` | Inference harness (HF Transformers, with a vLLM fallback). Prompt templates, answer parsing, logging. Structurally excludes the answer field from anything the model sees. |
| `rendereq_baselines.py` | B1 (mean token log-probability), B2 (verbalized confidence), B3 (self-consistency over K=8 samples at a fixed rendering), B4 (Khan & Fu 2024's consistency signal), B5 (prompt ensemble). |
| `rendereq_e3.py` | Error decomposition: queries the model for each intermediate read separately (fixed rendering) and classifies each instance as a perception failure (any bad read), a reasoning failure (all reads correct, answer wrong), or correct — the split reported in "Where the errors live." |
| `rendereq_e6.py` | The consensus self-training experiment (Section 6.4 / P4). LoRA fine-tunes Qwen2.5-VL-7B on its own K=8 majority-vote answer as a pseudo-label, no ground truth. Trains on 5 families (250 instances), holds out 2 (100 instances). |

### Scoring

| File | What it does |
|---|---|
| `score_predictions.py` | The only script that loads the answer key. Computes accuracy, REA, and RM against ground truth, and the head-to-head comparison table against every baseline. |

### Analysis — headline results

| File | What it does |
|---|---|
| `analyze_pooled.py` | Pools scored files across models/instantiations and computes the joint AUROC confidence interval. |
| `analyze_fig2a.py` | Data behind Figure 2(a): RM − SC accuracy delta and REA − B3 AUROC delta per model, with cluster bootstrap CIs. |
| `analyze_e2.py` | RM vs. self-consistency at a matched K=8 budget (Section 6.2 / Table "Aggregation"). |
| `analyze_e3.py` | Summarizes the perception-vs-reasoning error decomposition produced by `rendereq_e3.py`. |
| `analyze_e4.py`, `analyze_e4_replicated.py` | ECE and reliability-diagram numbers (Appendix "Calibration"). The `_replicated` version re-runs the original single-instantiation analysis on the pooled three-instantiation data with cluster bootstrap CIs — this is the version reported in the paper. |
| `analyze_e5.py`, `analyze_e5_replicated.py` | The K-ablation (K ∈ {1,2,4,8}). The `_replicated` version fixes two bugs in the original: (1) the correctness target was a K=24 model-majority vote rather than the exact programmatic answer, which is circular for a REA-AUROC computation; (2) it now uses the same three-instantiation pool as every other table. This is the version reported in the paper. |
| `analyze_e5b.py` | Per-factor style attribution (cross-level vs. within-level disagreement rate) — the basis for "Identity, not diversity" and Figure 2(b). |
| `analyze_e6.py` | Compares the fine-tuned model (from `rendereq_e6.py`) against the base model: accuracy and REA-AUROC on training vs. held-out families. |
| `analyze_v2.py` | Early single-instantiation analysis script, superseded by the three-instantiation pooled versions above; kept for provenance. |

### Analysis — supporting/robustness numbers (mostly Appendix material)

| File | What it does |
|---|---|
| `ablate_tau.py` | Sensitivity of REA-AUROC and RM accuracy to the numeric tolerance τ ∈ {1,2,5,10}%. |
| `compute_L.py` | Empirical diffuseness level L̂ (Proposition "Confident errors must be concentrated") per model and family. |
| `compute_rea_pair.py` | The unbiased pairwise REA statistic (Proposition "What REA estimates," part iii), compared against modal REA. |
| `compute_rfr_rer.py` | Render-flip rate (RFR) and render-equivalence robustness (RER) per model and family. |
| `per_family_2way_bootstrap.py` | Per-family REA-vs-B1 AUROC with a two-way cluster bootstrap (both model and instance resampled), since each family's pool repeats along both axes. |
| `rea_b1_combined.py` | Cross-validated logistic combination of REA and B1 — shows the two signals carry partly independent information. |
| `style_factor_bootstrap.py` | Per-style-factor lift with bootstrap CIs, computed after the rendering-pipeline fix described in the paper's replication appendix (the library factor could not be computed at all before that fix, since it never actually varied). |

## Reproducing a number end to end

```bash
export HF_HOME=/path/to/hf_cache            # set before loading any model
export TRANSFORMERS_CACHE=$HF_HOME/hub

python rendeq_generator.py --build data/rendeq_v4 --seed 0 --K 8
python rendereq_infer.py    --manifest data/rendeq_v4/manifest.jsonl \
                             --img-dir  data/rendeq_v4/images \
                             --model    Qwen/Qwen2.5-VL-7B-Instruct \
                             --out      results/v4_7b/seed0_scored.jsonl
python rendereq_baselines.py --predictions results/v4_7b/seed0_scored.jsonl \
                              --manifest    data/rendeq_v4/manifest.jsonl \
                              --out         results/v4_7b/baselines_seed0.jsonl
python score_predictions.py  --predictions results/v4_7b/seed0_scored.jsonl \
                              --manifest    data/rendeq_v4/manifest.jsonl \
                              --out         results/v4_7b/seed0_scored_full.jsonl
python analyze_pooled.py --models "7B:results/v4_7b/seed0_scored_full.jsonl"
```

Repeat with two more generator seeds and pool across all three instantiations
to reproduce the paper's headline numbers, which are always pooled over three
independently generated instantiations, never a single one (see the paper's
"Setup" paragraph and the replication appendix for why).

## What is not included

- **The RENDEQ dataset itself** (generated instances, manifests, rendered
  images) — released separately under CC-BY-4.0, not bundled with the code.
  Regenerate it with `rendeq_generator.py` using the seeds reported in the
  paper (0, 1, 2), or see the paper's supplementary material for a small
  illustrative sample.
- **Model weights, cached checkpoints, or a Python virtual environment** —
  install dependencies fresh via `requirements.txt`; model weights come from
  their original public sources (Qwen2.5-VL, InternVL2).
- **Raw result files** (scored predictions, baseline outputs) from the paper's
  own runs — the analysis scripts above regenerate every number from scratch
  given the dataset and a model.
- **Internal planning/status documents** — this release contains only the
  code needed to run the pipeline and reproduce the paper's numbers, not the
  project's own development history.

## A note on file paths in docstrings

Some module docstrings show example command-line invocations against paths
like `/ephemeral/rendeq_data_v2/...` or `/ephemeral/results/...`. These are
illustrative only, from the original development environment's scratch mount,
and do not need to exist — point every script's `--manifest`, `--img-dir`,
`--predictions`, etc. at wherever you generate and store your own data.

## Citation

If you use this code, please cite:

```bibtex
@misc{khanbayov2026doesconsensusmeancorrectness,
      title={When Does Consensus Mean Correctness? Measuring the Agreement-Accuracy Coupling with Semantics-Preserving Re-Rendering}, 
      author={Rasul Khanbayov and Hasan Kurban},
      year={2026},
      eprint={2608.05670},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2608.05670}, 
}
```

## License

MIT. See the paper's Ethics Statement for the corresponding data license
(CC-BY-4.0).
