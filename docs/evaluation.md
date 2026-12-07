# WasteWise evaluation workflow

This workflow adds local image preparation and reproducible zero-shot, retrieval, answer, and performance evaluation without replacing the application's existing benchmark data. It does not create labels. Results against unreviewed source-folder names are explicitly provisional agreement metrics, not human-validated accuracy.

## Local dataset and provenance

The local tree is under `data/external/new-dataset-trash-type-v2/`, with category folders located at `data/external/new-dataset-trash-type-v2/new-dataset-trash-type-v2/`. The scan found 8,407 readable images:

| Source folder | Images |
|---|---:|
| cardboard | 893 |
| e-waste | 993 |
| glass | 948 |
| metal | 901 |
| organic | 967 |
| paper | 853 |
| plastic | 891 |
| textile | 985 |
| trash | 976 |

The scan identified 8,392 JPEGs and 15 PNGs; all 8,407 decoded successfully. Width is 51–865 px (median 400), height is 88–867 px (median 384). File sizes range from 1,241 to 243,268 bytes (median 13,942; total 409,528,329 bytes).

The candidate [Kaggle dataset URL](https://www.kaggle.com/datasets/glhdamar/new-trash-classfication-dataset) is retained from project context but is not verified for this extracted tree; the release/version is unknown. License status is `not_checked` as requested; no license or redistribution permission is claimed. Technical evaluation can proceed without a license check. Folder labels are not independently reviewed visual ground truth.

The preparer recursively discovers images beneath category folders and preserves all nine supported labels, including separate `cardboard` and `paper`. It does not map visual categories to municipal routes. JPEG, PNG, and WebP files are included; other formats, corrupt images, and unmapped categories are explicitly listed as exclusions. The local scan found no excluded files. Do not modify, rename, move, or delete original images.

```text
data/external/new-dataset-trash-type-v2/
```

`data/` is ignored. Do not put credentials in command arguments, source files, or evaluation outputs. For any future download, use an account you control, retain source/license documentation, and extract the original tree unchanged.

## Prepare manifests and leakage-aware splits

Use the project Python 3.12 environment from the repository root:

```powershell
.\.venv312\Scripts\python.exe -m eval.prepare_dataset
```

This creates `data/processed/local-unverified-dataset/manifest.jsonl`, `splits.jsonl`, `summary.json`, `near_duplicate_candidates.jsonl`, and `split_distribution.svg`. The manifest includes relative paths, hashes, image metadata, raw and normalized folder labels, exclusion reasons, unverified source/release fields, `license_status: not_checked`, and exact-duplicate groups. Exact SHA-256 duplicates share the split group; original files are never removed. The three observed exact duplicate pairs are:

| Relative paths | SHA-256 | Conflicting source labels |
|---|---|---|
| `new-dataset-trash-type-v2/glass/glass115.jpg`; `new-dataset-trash-type-v2/metal/metal91.jpg` | `81546d1362d75fc60718e5852593c58f66f813e8c1e9d1eae6871fedb02e2868` | glass / metal |
| `new-dataset-trash-type-v2/glass/glass176.jpg`; `new-dataset-trash-type-v2/plastic/plastic152.jpg` | `c41b99aec8a3257c8668a2144ebbaf8042018f0a85d88e22bf4e413b43693dd8` | glass / plastic |
| `new-dataset-trash-type-v2/glass/glass389.jpg`; `new-dataset-trash-type-v2/plastic/plastic332.jpg` | `e971f4f8f50e960e454ea724cec922fc2988bbf4027aa48b553e139bb5890968` | glass / plastic |

The 64-bit dHash threshold of Hamming distance ≤4 is a review heuristic only. It found 86 connected candidate groups and 1,657 candidate pairs; 59 groups span source labels, and the largest group contains 124 images. Those large, cross-label components are a warning that transitive dHash grouping is likely over-inclusive, but the false-positive rate is unknown because the candidates have not been visually adjudicated. Therefore **near candidates are not excluded and do not determine splits**. With exact duplicates only, seed 42 currently yields 5,884 train / 1,263 validation / 1,260 test images. Forty heuristic groups / 778 candidate pairs cross split boundaries; inspect them before interpreting evaluation results. These sizes describe the current exact-only policy, not independent samples or human-verified labels. Upstream capture-session/subject metadata is unavailable.

The generated `split_distribution.svg` visualizes the per-category split counts. The current seed-42 breakdown is:

| Category | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| cardboard | 625 | 134 | 134 | 893 |
| e-waste | 695 | 149 | 149 | 993 |
| glass | 663 | 143 | 142 | 948 |
| metal | 631 | 135 | 135 | 901 |
| organic | 677 | 145 | 145 | 967 |
| paper | 597 | 128 | 128 | 853 |
| plastic | 624 | 134 | 133 | 891 |
| textile | 689 | 148 | 148 | 985 |
| trash | 683 | 147 | 146 | 976 |
| **Total** | **5,884** | **1,263** | **1,260** | **8,407** |

The command refuses to overwrite output files. Preserve prior outputs before intentionally regenerating with:

```powershell
.\.venv312\Scripts\python.exe -m eval.prepare_dataset --replace
```

Inspect the generated summary, SVG split chart, exclusions, exact duplicate list, and heuristic candidates before any benchmark.

## Independent annotation queues

Visual/material labels are separate from municipal disposal labels. After preparation, generate one blank visual review per included image:

```powershell
.\.venv312\Scripts\python.exe -m eval.annotation_queue generate-visual
```

This writes `eval/visual_annotation_queue.jsonl` with source-folder labels retained as provenance, but human labels left blank and status `pending`. It will not overwrite an existing queue unless `--replace` is supplied. Annotators should inspect the actual image and record a visual category independently of the source-folder label.

`eval/municipal_annotation_queue.jsonl` is a separate 22-topic queue (11 topics for each city) for visual item description, city-specific canonical route, route-changing clarification, official URL, and supporting evidence. `eval/retrieval_annotation_queue.jsonl` is a third queue for query-to-document relevance judgments. Neither queue is ground truth until human review and adjudication are recorded. Sources must use an allowed official domain for that case's city. A clarification-required disposal case has route `unknown` and one focused question.

Validate the municipal and retrieval queues, plus the generated visual queue when available:

```powershell
.\.venv312\Scripts\python.exe -m eval.annotation_queue validate
.\.venv312\Scripts\python.exe -m eval.annotation_queue validate --visual eval/visual_annotation_queue.jsonl
```

Annotation states are `pending`, `reviewed`, `disputed`, `adjudicated`, and `excluded`. The schema preserves reviewer IDs, review dates, adjudicator identity/date, conflicting visual votes or municipal reviewer proposals, and per-reviewer retrieval relevance votes. Only `adjudicated` municipal/retrieval cases are consumed by their corresponding scoring runners. The independent visual benchmark uses source-folder labels, explicitly not human ground truth; human-review quality reports must use the visual queue and state their reviewed sample count.

## Run benchmarks

### Zero-shot SigLIP

Install the optional model dependencies and ensure the pinned model revision is available in `HF_HOME`:

```powershell
.\.venv312\Scripts\python.exe -m pip install -e ".[vision]"
.\.venv312\Scripts\python.exe -m eval.vision_benchmark
```

The runner evaluates only the held-out test split and records the model/revision, nine independent prompts, top-1/top-3 agreement, macro/weighted F1, per-class results, confusion matrix, inference failures, a pending review queue, and local latency/memory observations. It does not tune prompts or thresholds. Scores are not confidence. The zero-shot class prompts are isolated to the benchmark and do not alter application prompts or municipal routing. The labels are unreviewed source-folder labels and dataset source/release are unverified; license status is `not_checked`. These and future scores must be presented only as provisional folder-label agreement, not real-world accuracy.

Outputs (`experiment.json`, `predictions.jsonl`, `failures.jsonl`, `review_queue.jsonl`, `per_class.csv`, `confusion_matrix.csv`, and `report.md`) are written to `eval/results/siglip-local-unverified-test/`. The command protects existing outputs unless `--replace` is passed. Keep the test split untouched when changing prompts or models; use validation data for any development decisions and reserve a new test set for final claims. The review queue is diagnostic only and never marks predictions as human-verified.

### Retrieval and disposal answers

These runs require completed and adjudicated human queues; they intentionally refuse to calculate metrics from pending labels:

```powershell
.\.venv312\Scripts\python.exe -m eval.retrieval_benchmark --config all
.\.venv312\Scripts\python.exe -m eval.answer_benchmark
```

The retrieval runner compares BM25, visual-candidate-plus-BM25, configured Qdrant hybrid, and configured hybrid plus reranker independently. Unconfigured services are reported as unavailable; they are never silently substituted. Every candidate uses strict city filtering and verified KB records. The answer runner scores the actual FastAPI `/answer` endpoint in English, German, and Turkish and reports route/source, clarification, unknown, grounding, city-contamination, language, and latency measures. Its image root defaults to the extracted dataset. Both produce immutable-by-default experiment outputs under `eval/results/`.

Gemini is generation-only, not a retrieval configuration. A live answer benchmark is refused if Gemini is enabled without an explicit command-line acknowledgement. Only run it when a private key, quota, and any associated usage cost are explicitly approved:

```powershell
.\.venv312\Scripts\python.exe -m eval.answer_benchmark --allow-gemini
```

### Performance profile

The local profile uses a deterministic sample of held-out test images and calls `/classify`, `/retrieve`, and `/answer` without Gemini:

```powershell
.\.venv312\Scripts\python.exe -m eval.profile --limit 12 --repeats 2
```

It records model initialization, the first classification after model load, warm classification latency, preprocessing, endpoint latencies, and available RSS/working-set observations. The default sample is 12 test images with two repeats; repeated requests over the same images are not independent samples and are not an SLA. It refuses to run when Gemini is enabled.

## Interpretation and failure analysis

Do not treat source-folder labels as independently verified visual truth or as municipal disposal routes. Do not infer city-specific disposal rules from the visual dataset. Route/source evaluation requires separate, human-adjudicated municipal cases grounded in current official guidance. Pending and disputed cases must not enter benchmark metrics. Review `docs/failure_analysis.md` before interpreting errors.

The Phase 4 runners produce descriptive point estimates and do not replace the project's intended S0-S3 same-case/model/seed comparisons or their confidence-interval and paired-statistical reporting. No S0-S3 runner or prior `eval/results/runs_*.jsonl` artifact was present in the audited workspace. Preserve that methodology if adding those experiments; do not infer missing runs from documentation alone.

## Current local execution (2026-12-07)

Preparation completed from `data/external/new-dataset-trash-type-v2/`. The 8,407-row manifest and split file are in `data/processed/local-unverified-dataset/`; exact-duplicate groups do not cross splits. All nine categories are present, no images were excluded, and license provenance remains `not_checked`. The full visual annotation queue has 8,407 pending rows; the separate municipal and retrieval queues each have 22 pending cases.

The pinned SigLIP run processed all 1,260 test-split images on CPU using revision `7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed`. It reported 64.29% top-1 and 88.89% top-3 source-folder agreement, macro F1 0.6288, weighted F1 0.6294, and zero inference failures. Its `failures.jsonl` and `review_queue.jsonl` contain 450 source-label/model disagreements; these are pending human inspection, not confirmed annotation errors. Labels remain unreviewed, so every score is preliminary folder-label agreement, not human-validated accuracy. Similarity values remain ranking scores, not confidence.

The full run took 2,359.9 seconds wall time; model initialization was 30.79 seconds, first classification 3.29 seconds, and warm per-image classification median/p95 were 2.020/2.513 seconds. The 12-image local API profile (two repeats per image) selected CPU and recorded model initialization 11.09 seconds; `/classify` median/p95 1.285/1.583 seconds, `/retrieve` 0.00361/0.00567 seconds, and `/answer` 1.284/1.547 seconds. It made 24 requests to each endpoint across both cities and all three languages, with zero Gemini calls. All 24 answers were `unknown`; 18 contained non-empty evidence and every such record matched the requested city, while six had no evidence. RSS/peak memory could not be collected because `psutil` is unavailable.

Transformers emitted non-fatal warnings that the cached SigLIP text config declares BOS/EOS token IDs 49406/49407 despite vocabulary size 32,000. The tokenizer emitted in-range IDs and all 1,260 inferences completed, but this config inconsistency should be investigated before relying on model quality. No fine-tuning, Gemini request, paid service, or original-image modification occurred.

The retrieval and answer metric commands were attempted and refused to score because no municipal or retrieval cases are adjudicated. These metrics require human review/adjudication; the API profile is a latency and city-filter smoke check, not a substitute. See `docs/failure_analysis.md` for the observed confusion pairs and review guidance.
