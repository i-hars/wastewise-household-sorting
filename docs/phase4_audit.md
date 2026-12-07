# Phase 4 audit

Audit date: 2026-12-06

## Existing implementation

- The FastAPI endpoints, React/Vite frontend, city-specific answer pipeline, pinned SigLIP CLIP-family model, multilingual retrieval, Qdrant hybrid search, and deterministic answer fallback are implemented. The current model and runtime design are described in [README.md](../README.md) and [PROJECT_STATUS.md](../PROJECT_STATUS.md).
- The existing evaluation code consists of `eval/dataset.py` (a 22-row, still-unreviewed annotation queue validator) and `eval/smoke.py` (four deterministic retrieval checks). It has no dataset scanner, split generator, zero-shot metric runner, RAG benchmark runner, or end-to-end disposal benchmark.
- Existing model tests mock inference; a prior real SigLIP smoke request is documented, but it is not a benchmark.
- The current visual prompts are application-oriented, not the eight Kaggle material labels. In particular, they do not have direct `metal`, `plastic`, or `trash` classes. A separate evaluation prompt set is required; application prompts must remain unchanged.

## Candidate Kaggle page metadata (not matched to the local tree)

Historical note: the following source-page research is retained from the 2026-12-06 project audit. It was not revisited or re-verified during the current execution. It does not establish provenance or license status for the local copy; generated provenance records continue to use `license_status: not_checked`.

The official page and public Kaggle metadata endpoint for the candidate URL were checked:

- Dataset: [New Trash Classfication Dataset](https://www.kaggle.com/datasets/glhdamar/new-trash-classfication-dataset), version 3, last updated 2025-07-07.
- Kaggle declares **Attribution 4.0 International (CC BY 4.0)** and a 409,529,079-byte ZIP.
- The candidate publisher describes 8,000 images with 1,000 per class: `plastic`, `paper`, `metal`, `glass`, `organic`, `e-waste`, `textile`, and `trash`. This differs from the nine folders in the local scan below and is not evidence that the local tree came from this release. At the original audit, no local files were available to verify the candidate publisher's counts, folders, formats, or labels.
- The publisher says the release combines three upstream datasets. Their Kaggle source pages declare: [Mostafa Mohamed's Garbage Classification](https://www.kaggle.com/datasets/126ab2c7f7e22add276bc29e44b97f635e3f6a04368afb20130a83518a9056b9) as ODbL 1.0 for the database with contents credited to original authors; [RealWaste](https://www.kaggle.com/datasets/joebeachcapital/realwaste) as CC BY 4.0; and [Kaan Çerkez's balanced waste dataset](https://www.kaggle.com/datasets/kaanerkez/waste-classfication-dataset) as CDLA-Permissive 1.0. This source chain is not a single uniform license; retain source attribution and review the upstream terms before redistribution. The Kaggle page's CC BY declaration is recorded as the aggregate release's declared license, not a legal conclusion about rights in every component image.
- An anonymous, one-byte ranged download probe returned HTTP 400. No archive or images were downloaded through that probe and no Kaggle credentials were inspected. This metadata describes the candidate Kaggle listing only; it does not establish that the current local tree came from that listing or release.

## Original Phase 4 implementation constraints

- Keep all external images under ignored `data/`; never rewrite or redistribute source images.
- Preserve the local tree's source folder labels. Do not infer a mapping from a candidate publisher's taxonomy.
- Treat source folder names as unverified visual labels, not independently verified truth and never as municipal disposal routes.
- Do not train or tune on the held-out test split. No model fine-tuning is planned.
- At the time of this original 2026-12-06 audit, there were no local image counts, splits, zero-shot metrics, failure examples, or data-derived performance results.

## Phase 4 implementation status

- Added `eval/prepare_dataset.py` for recursive image scanning, explicitly unverified provenance metadata, exclusions, exact/near-duplicate reporting, and deterministic exact-duplicate-aware splits.
- Added `eval/vision_benchmark.py` for held-out zero-shot SigLIP evaluation and `eval/annotation_queue.py` for generating pending visual review rows and validating separate visual, municipal, and retrieval queues.
- Added `eval/annotation_models.py`, `eval/retrieval_benchmark.py`, `eval/answer_benchmark.py`, and `eval/profile.py` for independent human judgments, adjudicated-only retrieval/answer scoring, and local performance observations. These do not modify application routes or prompts.
- The new Phase 4 benchmark reports descriptive point estimates. It does not replace the required S0-S3 comparison protocol or claim confidence intervals/paired significance tests. No S0-S3 runner or `eval/results/runs_*.jsonl` artifact was present in the audited workspace; this task did not synthesize or rewrite experiment records.
- `data/external/new-dataset-trash-type-v2/` and `eval/results/` were both absent during the original audit. The later discovery below supersedes the dataset-presence statement; human-ground-truth runs remain blocked.

## Follow-up local dataset discovery and readiness (2026-12-07)

The actual image root is `data/external/new-dataset-trash-type-v2/new-dataset-trash-type-v2/`, nested under the preparation command's default recursive source. It contains 8,407 readable images with no excluded/corrupt files. The nine folder counts are cardboard 893, e-waste 993, glass 948, metal 901, organic 967, paper 853, plastic 891, textile 985, and trash 976. These are local scan counts, not a claim about a Kaggle release.

The candidate Kaggle URL above is retained only with status `unverified_for_local_tree`; the exact release/version is unknown. License status was not checked for this execution and is recorded as `not_checked`; no license or redistribution claim is made. Neither source nor license status blocks local technical evaluation.

All nine categories are kept distinct. In particular, cardboard is not mapped to paper, and no visual category is mapped to a municipal disposal route. The evaluation-only SigLIP prompt set contains all nine categories; application prompts and municipal routing remain unchanged.

Exact SHA-256 duplicate pairs are grouped together for splitting and remain untouched on disk:

| Relative paths | SHA-256 | Conflicting folders |
|---|---|---|
| `new-dataset-trash-type-v2/glass/glass115.jpg`; `new-dataset-trash-type-v2/metal/metal91.jpg` | `81546d1362d75fc60718e5852593c58f66f813e8c1e9d1eae6871fedb02e2868` | glass / metal |
| `new-dataset-trash-type-v2/glass/glass176.jpg`; `new-dataset-trash-type-v2/plastic/plastic152.jpg` | `c41b99aec8a3257c8668a2144ebbaf8042018f0a85d88e22bf4e413b43693dd8` | glass / plastic |
| `new-dataset-trash-type-v2/glass/glass389.jpg`; `new-dataset-trash-type-v2/plastic/plastic332.jpg` | `e971f4f8f50e960e454ea724cec922fc2988bbf4027aa48b553e139bb5890968` | glass / plastic |

The dHash ≤4 heuristic produced 86 connected groups and 1,657 candidate pairs; 59 groups span source labels and the largest group contains 124 images. This is broad enough to risk over-grouping visually similar objects. Near candidates remain a separate diagnostic output and are not excluded or used for split assignment. The exact-only seed-42 split is 5,884 train, 1,263 validation, and 1,260 test images; 40 heuristic groups / 778 candidate pairs cross split boundaries. The manifest, split file, summary, candidates, and distribution chart have since been generated. No original images have been changed.

## Follow-up execution (2026-12-07)

The pinned SigLIP model processed all 1,260 test-split images on CPU. Preliminary source-folder agreement was 64.29% top-1, 88.89% top-3, macro F1 0.6288, and weighted F1 0.6294, with zero inference failures. There are 450 source-label/model disagreements in the pending human review queue. These remain unverified folder-label comparisons and do not support accuracy claims. The benchmark and performance profile are recorded in [evaluation.md](evaluation.md), with observed confusions and review guidance in [failure_analysis.md](failure_analysis.md).

The 12-image local API profile exercised `/classify`, `/retrieve`, and `/answer` in Düsseldorf and Bonn and in English, German, and Turkish. It made no Gemini calls. All 24 answer requests returned `unknown`; 18 contained non-empty evidence, all city-filtered, and six had no evidence. RSS/peak memory was unavailable because `psutil` is not installed. Retrieval and answer metric runners refused to score because no cases had been adjudicated. No fine-tuning, paid service, license investigation, or image modification was performed.
