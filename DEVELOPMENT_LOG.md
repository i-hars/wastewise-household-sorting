# Development log

## 2026-12-06 — Phase 4 evaluation framework

- Audited the current evaluation implementation, source metadata, documentation, and test coverage. Existing model inference and one prior real SigLIP smoke photo were not treated as an accuracy benchmark. Confirmed no Kaggle archive is present locally.
- Verified public Kaggle metadata for dataset version 3 and its declared license/taxonomy. Documented that the publisher's folder labels and reported counts are not independently verified locally, the taxonomy differs from the requested list, and upstream components report differing license terms. No data or credentials were downloaded.
- Added recursive manifest preparation, file/hash/image metadata and exclusions, exact and heuristic near-duplicate grouping, deterministic group-aware splits, and a held-out test-only zero-shot SigLIP runner with per-class and performance outputs.
- Added distinct schemas for human visual labels, city-specific disposal ground truth, and retrieval relevance; generated-queue and validation tooling; adjudicated-only retrieval and end-to-end answer runners; and a local performance profiler that refuses Gemini-enabled settings.
- Added evaluation and failure-analysis documentation with manual download/extraction, annotation gates, exact commands, data/label limitations, and honest status. No existing experiment output or application behavior was modified.
- Phase 4 remains externally blocked for data-dependent runs: a user-controlled manual Kaggle download is needed, and municipal/retrieval evaluation additionally requires human review and adjudication. No labels or scores were fabricated.
- Audit confirmed there is no local `eval/results/` directory, no `runs_*.jsonl` artifact, and no S0-S3 runner. The new Phase 4 point-estimate reports are separate; intended same-case/model/seed comparisons, confidence intervals, and paired-statistical reporting remain a follow-up rather than being fabricated.
- Final validation: Python 3.12 **93 passed** and Python 3.15 **93 passed** (one existing Starlette/AnyIO deprecation warning each); Python 3.12 `compileall` passed; `eval.annotation_queue validate` passed with 22 pending municipal and 22 pending retrieval cases; `eval.dataset` validated 22 unreviewed legacy cases; KB validation passed for 22 seed and 22 runtime records; all four retrieval smoke checks passed; `pip check` found no broken requirements.
- A no-cost offline FastAPI `TestClient` smoke passed `/health`, Bonn-only `/retrieve`, and Bonn banana-peel `/answer` in English, German, and Turkish, each with organic-waste route and Bonn evidence. Gemini and remote Qdrant were explicitly disabled for this check.
- CLI `--help` checks passed for the dataset preparer, annotation queue, visual benchmark, retrieval benchmark, answer benchmark, and performance profiler. Kaggle visual inference and benchmark commands were not run because the dataset directory is absent.

## 2026-12-07 — Dataset provenance, labels, and split readiness

- Discovered the image tree at `data/external/new-dataset-trash-type-v2/new-dataset-trash-type-v2/`. A read-only recursive scan found 8,407 readable images, zero corrupt/unsupported images, and nine folders: cardboard 893, e-waste 993, glass 948, metal 901, organic 967, paper 853, plastic 891, textile 985, trash 976.
- The local README lacks source URL, release/version, and license details. Kept the candidate Kaggle URL marked `unverified_for_local_tree`; release/license metadata stays null. The candidate page's version/license declaration is not attributed to this tree. No credentials were used.
- Updated dataset preparation and the visual annotation schema to retain all nine categories and call labels source-folder labels rather than publisher labels. The evaluation-only SigLIP prompts distinguish cardboard from paper; municipal routes and application prompts were not changed.
- Exact SHA-256 groups alone now constrain splits. The three cross-category pairs, full hashes, paths, and conflicting labels are recorded in `docs/evaluation.md`. The dHash ≤4 heuristic remains a separate diagnostic: 86 groups / 1,657 pairs, 59 cross-label groups, largest group 124 images. Exact-only seed-42 split calculation gave 5,884 / 1,263 / 1,260 train/validation/test samples; 40 near groups / 778 candidate pairs cross split boundaries.
- Verified the in-memory preparation results with assertions for all nine class counts, unverified provenance fields, three exact duplicate groups, no exact-group split leakage, and the expected split/near-candidate counts. No manifests or splits were written and no original images were modified.
- Python 3.12 and 3.15 full suites each pass **96 tests** (one existing Starlette/AnyIO deprecation warning); Python 3.12 `compileall -q service agent rag kb vision eval tests` passes. Focused dataset/vision/annotation tests passed before the final full-suite runs.
- No SigLIP dataset benchmark, training/fine-tuning, Gemini call, paid service, human annotation, or final benchmark claim was made. Manual source/version/license confirmation remains outstanding.

## 2026-12-06 — Phase 2 audit and test baseline

- Re-inspected the complete workspace and read `README.md`, `PROJECT_STATUS.md`, `DEVELOPMENT_LOG.md`, and `IMPLEMENTATION_PLAN.md`, followed by the API, schemas/config, agent, CLIP, RAG, KB, evaluation, deployment, workflow, and test files.
- Confirmed no frontend exists. Audited `/health`, `/classify`, `/retrieve`, and `/answer`; `/answer` accepts multipart form data and already supports optional image uploads. CORS was not configured.
- Reran the existing suite before changes: Python 3.12 **36 passed**; Python 3.15 **36 passed**. Each run reports the same upstream Starlette/AnyIO deprecation warning.
- Baseline API probes: Düsseldorf banana peel, Bonn paper, Bonn textile clarification, and Düsseldorf small electrical appliance produced supported responses. Bonn banana peel had no evidence; chemical waste and an unknown item conservatively returned `unknown` without a source.
- Rechecked the official Bonn biowaste page already referenced in the KB: it describes fruit/vegetable kitchen scraps and peels. The source supports adding a banana-peel search synonym to that existing record; it does not justify inventing broader handling instructions.
- Tooling: Node `v26.13.1` and npm `11.20.0` are available; use `npm.cmd` because PowerShell blocks `npm.ps1`. Docker CLI is unavailable.

## 2026-12-06 — Initial project foundation

- Inspected the supplied VS Code folder: empty and not an existing repository. No prior code, model, dataset, benchmark, or evaluation data was imported.
- Recorded the detailed build plan in `IMPLEMENTATION_PLAN.md`.
- Checked official AWISTA Kommunal Düsseldorf and bonnorange Bonn source pages for the selected Abfall-ABC entries; added concise paraphrased evidence and URLs, not page snapshots.
- Implemented the API/configuration, canonical routes, source schema and seed records, lexical retrieval, optional Qdrant/embedding path, CLIP and Gemini adapters, answer/clarification flow, KB checks, Docker Compose, n8n export, documentation, and focused tests.

## 2026-12-06 — Verification

- Installed project base/test dependencies in workspace-local Python 3.12 and 3.15 virtual environments.
- Both environments: `python -m pytest -p no:cacheprovider` — **36 passed**. One upstream Starlette/AnyIO `BlockingPortal` deprecation warning remains.
- Both environments: `python -m compileall -q service agent rag kb vision eval` — passed; `python -m pip check` — no broken requirements.
- Python 3.12: `python -m rag.retriever validate` — 22 seed records and 22 runtime records validated; all 22 runtime records are verified and retrievable.
- Python 3.12: `python -m eval.smoke` — four deterministic retrieval smoke checks passed.
- Started Uvicorn under Python 3.12 and made live HTTP requests: health returned 22 records in `local_lexical` mode; Bonn battery retrieval returned Bonn evidence and a bonnorange URL; Düsseldorf banana-peel answer returned `organic_waste` and the AWISTA URL; an unspecified Bonn textile query returned `unknown` and one clarification question. The test server was stopped afterward.
- Built a Python 3.12 wheel with `pip wheel --no-deps`; checked that `kb/seed_records.json` is included. Removed the generated wheel-build directory afterward.
- Checked Docker Compose YAML and n8n JSON/workflow JavaScript syntax. Docker and n8n runtime execution were unavailable.
- A Git status check confirmed the workspace has no `.git` repository. `.env` was absent at audit time; no credentials were exposed or added.

## External validation still required

- Download CLIP weights and test inference with a user-provided image; optional vision dependencies are installed and imports have been checked.
- Verify dense retrieval with model weights and a built Qdrant index; optional RAG packages are installed but no index/model cache is available.
- Test Gemini only with a privately configured API key and available quota; no paid or live request has been made.
- Run Docker and import/execute the workflow in n8n where those services are available.
- Human verification/adjudication and model evaluation are not performed: this new project has no benchmark or human-labeled dataset.

## 2026-12-06 — Phase 2 frontend and integration

- Implemented the React/TypeScript/Vite/Tailwind client, localized for English, German, and Turkish, with city selection, text input, image drop/upload/preview/removal, health status, errors, evidence links, clarification, and explicit unknown rendering.
- Connected the client to the existing multipart `/answer` and `/health` contracts through a Vite `/api` proxy; added same-origin Nginx routing for Docker and validated exact-origin CORS configuration for direct API access.
- Added Bonn banana-peel synonyms in all supported query languages to an already verified Bonn source record; regenerated the ignored runtime KB. Added backend tests for Bonn banana peel, multipart corrupt-image rejection, and CORS.
- Frontend tests verify request payloads, source display, clarification behavior, service failure, city mismatch, image upload, and unsupported file types. Six tests pass; lint and the TypeScript/Vite production build pass.
- Live browser-to-API checks passed for banana peel in both cities, paper/cardboard, textile clarification, electrical waste, Bonn batteries, and an unsupported chemical pesticide query. Responses used only the selected city's evidence, displayed official source links where supplied, and returned English, German, and Turkish explanations. A corrupt PNG produced HTTP 400; the stopped API produced a visible unavailable state and HTTP 502.
- A valid tiny PNG reached the real API and was validated, but the offline model-cache test returned HTTP 503 because CLIP weights are not cached. This confirms the fallback error, not image recognition. The tiny image was an in-memory smoke fixture, not benchmark data.
- The mobile viewport check at 390px found no horizontal overflow. Docker Compose YAML parsed, but Docker is unavailable and no container or n8n runtime test was possible.
- Final automated checks: Python 3.12 **42 passed**, Python 3.15 **42 passed** (same upstream Starlette/AnyIO deprecation warning); package checks and compile passed; 22 KB records validated; four retrieval smoke checks passed; frontend **6 passed**, lint passed, production build passed. Optional Qdrant/embedding/Torch/Transformers packages installed and imports (including CLIP classes) passed; no model weights, Qdrant index, Gemini call, or human evaluation were produced.

## 2026-12-06 — Phase 3 multimodal pipeline

- Audited the vision, agent, service, retrieval, knowledge-base, evaluation, and documentation paths. Found uncalibrated CLIP/retrieval thresholds, no safe optional-service fallback for Gemini/Qdrant, lexical overlap rather than BM25, no evaluation schema/queue, and no existing waste-item photos.
- Switched the pinned image/text encoder to `google/siglip-base-patch16-224` at revision `7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed` (Apache-2.0). The default `openai/clip-vit-base-patch32` lacked clear license metadata and was not downloaded. Added lazy `AutoModel`/`AutoProcessor` loading, `HF_HOME` cache use, EXIF-aware bounded preprocessing, reusable model state, thread locks, normalized embeddings, and top-k cosine ranking. Added SentencePiece to the optional vision dependencies after the first real load identified it as missing.
- Exercised real FastAPI `/classify` and `/answer` requests using Commons file [Banane-A-05 cropped.jpg](https://commons.wikimedia.org/wiki/File:Banane-A-05_cropped.jpg), released to the public domain by Priwo. The top candidates were organic (0.5508), unknown (0.5222), and textiles (0.4966); these are uncalibrated ranking values. Six complete image-to-answer requests across Düsseldorf/Bonn and English/German/Turkish returned `unknown` with one food-waste-vs-textiles question and evidence only from the selected city. This smoke check demonstrates operational inference and conservative orchestration, not route accuracy or a benchmark result. The photo was not saved in the project.
- Verified the browser upload/preview-to-result path against the live API, including Bonn/English and Düsseldorf/Turkish; the UI displayed `unknown`, a localized question, and clickable selected-city official sources. The model was loaded once and reused. On this local Python 3.12 process the first image request took 21.30 seconds including model initialization; the next warm request took 1.71 seconds (one observation, not an SLA).
- Reworked deterministic retrieval to BM25, preserving exact city and verified-record filters. Kept optional multilingual embeddings/Qdrant RRF, added lexical fallback when dense retrieval fails, and made CrossEncoder reranking optional and failure-tolerant. Removed numeric CLIP and relevance thresholds from answer selection; text decisions require lexical evidence, and conflicting image candidates ask a localized question.
- Built a local 22-record Qdrant index with the Apache-2.0 multilingual model `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`. Direct queries for Düsseldorf banana peel and Bonn paper/battery returned matching city-scoped records. A FastAPI `/retrieve` request returned Bonn evidence and the lifespan shutdown closed its cached local Qdrant client. Remote Qdrant was not run.
- Gemini output now has strict structured validation, fixed route/source checks, URL rejection inside generated prose, bounded retry/token accounting, and a deterministic localized fallback for expected provider errors. Tests mock valid, malformed, and failed responses; no live Gemini request was made and no credential value was printed or used.
- Added `eval/dataset.py` with Pydantic validation and `eval/annotation_queue.jsonl` with 11 coverage topics per city; all 22 entries remain unreviewed and have null images/ground truth. No labels or accuracy metrics were fabricated.
- Updated README, project status, and implementation plan to record the exact model/configuration, verified tests, observed image ambiguity, and external/human gates.

## 2026-12-07 — Phase 4 preparation, zero-shot run, and API profile

- Ran `.\.venv312\Scripts\python.exe -m eval.prepare_dataset` on the existing local tree. It wrote an 8,407-row manifest and split assignment, with all nine raw categories preserved and no excluded/corrupt images. Train/validation/test sizes are 5,884/1,263/1,260. Three cross-label SHA-256 duplicate groups are kept in one split each; near-duplicate candidates remain diagnostic-only (86 groups / 1,657 pairs, 40 groups / 778 pairs span splits). Generated the visual review queue and validated it; all 8,407 visual entries remain pending.
- Provenance records retain the candidate source URL as unverified for this local tree, with release/version unknown and `license_status: not_checked`. No license was checked during this execution, no attribution/permission claim was made, and no original image was moved or changed.
- Ran the pinned `google/siglip-base-patch16-224` revision `7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed` on the complete held-out test split (n=1,260, CPU). It produced 64.29% top-1 and 88.89% top-3 source-folder agreement, macro F1 0.6288, weighted F1 0.6294, and zero inference failures. The 450 mismatches are pending human review; no causes or labels were inferred. This is preliminary agreement with unreviewed folder names, not validated accuracy.
- The largest observed disagreements were trash→metal (85), e-waste→metal (66), paper→plastic (29), cardboard→plastic (26), and metal→plastic (25). Full per-class results, confusion matrix, predictions, and review queue are in `eval/results/siglip-local-unverified-test/`.
- Ran `eval.profile` offline on 12 test images with two repeats. CPU model-load time was 11.09 s; `/classify`, `/retrieve`, and `/answer` median latencies were 1.285 s, 0.00361 s, and 1.284 s. It exercised both cities and all three languages with zero Gemini calls. All 24 answers were `unknown`; 18 contained non-empty evidence from only the selected city and six had none. RSS/peak memory was unavailable because `psutil` is not installed.
- Retrieval and answer benchmark runners were attempted and refused to calculate metrics because their 22 municipal and 22 retrieval cases have no adjudicated labels. Transformers also emitted non-fatal warnings for cached SigLIP BOS/EOS token IDs outside the declared text vocabulary; inference completed and observed tokenizer IDs were in range. The config discrepancy is documented for follow-up.
- Focused dataset/benchmark/annotation tests: **17 passed**. Full Python 3.12 and 3.15 suites: **97 passed each**, with only the existing Starlette/AnyIO deprecation warning. Python compilation passed; four retrieval smoke checks passed; the KB's 22 records validated; all three annotation queues validated with their pending row counts. Frontend: **6 tests passed**, lint passed, and the TypeScript/Vite production build passed.
