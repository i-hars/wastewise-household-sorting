# Project status

Updated: 2026-12-07

## Phase 4 — dataset prepared; preliminary model/profile runs complete; human evaluation pending

- The local image tree is `data/external/new-dataset-trash-type-v2/new-dataset-trash-type-v2/`. A recursive scan found 8,407 readable images, no corrupt/unsupported images, and nine separate folders: cardboard 893, e-waste 993, glass 948, metal 901, organic 967, paper 853, plastic 891, textile 985, trash 976.
- The candidate Kaggle URL is retained as unverified for this tree; the exact release/version is unknown. License status is `not_checked` by design; no license or redistribution permission is claimed. This does not block technical evaluation.
- All nine visual categories remain distinct: cardboard is not mapped to paper, and no image category is mapped to a municipal route. SigLIP's evaluation-only prompt list now covers the nine categories; application prompts and route taxonomy remain unchanged.
- Exact duplicate splitting uses SHA-256 only. Three cross-label pairs are recorded with hashes and labels in [docs/evaluation.md](docs/evaluation.md). Original images are untouched. dHash Hamming distance ≤4 is separate diagnostic data only: 86 candidate groups / 1,657 pairs, 59 groups span source labels, and the largest group has 124 images.
- The prepared seed-42 split has 5,884 train / 1,263 validation / 1,260 test samples. Forty heuristic groups / 778 pairs cross split boundaries; only SHA-256 exact duplicates affect splits. Outputs are in `data/processed/local-unverified-dataset/`, including the manifest, splits, summary, candidate pairs, and SVG distribution chart. All 8,407 visual annotation cases are pending.
- The pinned SigLIP test-only benchmark processed all 1,260 images on CPU: top-1 source-folder agreement 64.29%, top-3 88.89%, macro F1 0.6288, weighted F1 0.6294, and zero inference failures. Its 450 folder-label/model disagreements are queued for human inspection and are not confirmed label errors. All scores are preliminary because labels and provenance are unverified. Results are in `eval/results/siglip-local-unverified-test/`.
- The local 12-image API profile (two repeats) ran on CPU in both cities and all three languages with Gemini calls disabled. Model initialization was 11.09 seconds; classify/retrieve/answer median latencies were 1.285/0.00361/1.284 seconds. All 24 answers were `unknown`; 18 had non-empty evidence, all city-filtered, and six had no evidence. RSS/peak memory was unavailable because `psutil` is not installed. Details are in [docs/evaluation.md](docs/evaluation.md).
- Retrieval and answer metric runners were attempted and refused to score because their 22-case queues contain no adjudicated labels. Fine-tuning, Gemini, paid services, and original-image modification were not performed. No human-validated accuracy or municipal answer-quality claim exists.
- Transformers emitted non-fatal warnings for cached SigLIP text-config BOS/EOS IDs outside the declared vocabulary. All 1,260 inferences completed and tokenizer IDs were in range; investigate the config warning before relying on model quality. See [docs/failure_analysis.md](docs/failure_analysis.md).
- The existing Phase 4 point-estimate runners remain separate from the preserved S0-S3 same-case/model/seed comparison methodology and its confidence intervals/paired statistics. No prior run artifacts were overwritten.
- Phase 4 test and compile results for the latest changes are recorded in the 2026-12-07 development log below.

## Phase 3 — core pipeline implemented; evaluation limits remain

- Replaced the unpinned OpenAI CLIP default with Google SigLIP `google/siglip-base-patch16-224`, pinned to revision `7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed` (Apache-2.0). The loader uses Hugging Face `AutoModel`/`AutoProcessor`, lazy single-model reuse, a model-load lock, serialized inference, EXIF-aware RGB preprocessing, and image/text embeddings. The optional vision extra now includes SentencePiece.
- A real `/classify` request processed a public-domain Wikimedia Commons banana-peel photograph. The top candidates were organic (0.5508), unknown (0.5222), and textiles (0.4966). These are normalized cosine ranking values, not confidence. The full `/answer` requests for both cities and all three languages returned `unknown`, one food-waste-vs-textiles clarification, and evidence only from the selected city. This verifies inference and conservative city-grounded orchestration, not route accuracy.
- Replaced lexical overlap with BM25. Optional multilingual embeddings and Qdrant remain hybrid-ranked with RRF, exact city filtering, verified-record filtering, duplicate-ID fusion, and lexical fallback on optional-service failures. A local Qdrant index built 22 records using `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (Apache-2.0); Bonn and Düsseldorf query smoke checks returned selected-city records. Remote Qdrant and a remote outage were not exercised.
- Added opt-in cross-encoder reranking (`RERANKER_MODEL`); missing/incompatible reranker errors preserve the existing retrieval order. Answer selection requires lexical evidence and no longer uses invented numeric relevance or CLIP confidence thresholds. Image candidates that retrieve conflicting canonical routes produce one localized clarification rather than a route.
- Expected Gemini provider/validation errors now log and fall back to the fixed localized explanation. Unit tests cover the fallback; no live Gemini request was made and no credential value was printed or used.
- Added the Pydantic evaluation schema (`eval/dataset.py`) and a 22-row queue covering 11 topics in each city. All rows have no photo or ground truth and remain `unreviewed`; no accuracy result is produced.
- Browser verification uploaded the public-domain photo through the existing frontend and real `/answer` endpoint. The result rendered as `unknown` with two selected-city official source links. API calls covered both cities and all three languages; no image-derived disposal route was claimed.
- In the local Python 3.12 API process, the first image request (including model initialization) took 21.30 seconds; a warm request took 1.71 seconds. This is a single local observation, not a latency guarantee.

## Phase 2 — completed local implementation and verification

- Added a responsive React, TypeScript, Vite, and Tailwind application with English, German, and Turkish controls, Düsseldorf/Bonn selection, text input, image drag/drop/upload/preview/removal, loading and error states, evidence-backed results, unknown results, and clarifications.
- Connected the browser to the existing multipart `/answer` endpoint and `/health` endpoint through a same-origin `/api` proxy. Added exact-origin CORS validation for direct cross-origin use and a Docker/Nginx frontend service.
- Added Bonn banana-peel synonyms in English, German, and Turkish to the existing verified Bonn biowaste record. Refreshed the generated runtime KB without changing evaluation data.
- The frontend validates the response city/language, canonical route, verified evidence, and HTTPS official municipal source host before displaying a resolved route. It does not show unsupported confidence scores.
- Live browser-to-API checks returned one canonical route and selected-city evidence for Düsseldorf and Bonn banana peel, Bonn paper/cardboard, Düsseldorf electrical waste, and Bonn batteries. A Bonn textile question returned `unknown` plus one route-changing clarification. An unsupported Düsseldorf pesticide query returned `unknown` with no invented source. English, German, and Turkish explanation responses were observed.
- A corrupt image returned HTTP 400 and a visible error. A valid tiny PNG reached the API and returned HTTP 503 with the explicit missing-CLIP-weights message; no image classification success is claimed. Stopping the API produced a visible offline state and HTTP 502 error; restoring it returned health status with 22 records.
- Browser inspection at a 390px viewport found no horizontal overflow. Compose YAML was parsed, but Docker is not installed and container startup was not tested.

## Automated checks

- Python 3.12: `.venv312\Scripts\python.exe -m pytest -p no:cacheprovider --tb=short -q` — **97 passed**, one upstream Starlette/AnyIO deprecation warning.
- Python 3.15: `.venv\Scripts\python.exe -m pytest -p no:cacheprovider --tb=short -q` — **97 passed**, the same upstream deprecation warning. The focused Phase 4 dataset/benchmark/annotation suite also passed **17 tests**.
- Python 3.12 compilation passed; `python -m rag.retriever validate` validated 22 seed/runtime records; `python -m eval.smoke` passed four deterministic retrieval checks. The annotation queue validator confirmed 8,407 pending visual cases and 22 pending cases each for municipal and retrieval annotations.
- Frontend: `npm.cmd test -- --reporter=dot` — **6 passed**; `npm.cmd run lint` — passed; `npm.cmd run build` — passed.
- A local Qdrant index built all 22 verified records and returned city-filtered hits for Düsseldorf and Bonn queries. A FastAPI `/retrieve` request returned Bonn evidence and the app lifespan closed the cached local Qdrant client. The browser served on port 5173 and the API returned healthy on port 8000 during live upload verification.
- Optional Qdrant, Sentence-Transformers, Torch, Transformers, and SentencePiece dependencies were installed in the Python 3.12 environment. The pinned SigLIP weights loaded and real inference ran; its outputs remain uncalibrated.

## Remaining external validation

- **Vision quality:** SigLIP processed the 1,260-image test split with zero inference failures, but source-folder labels are unreviewed; 450 mismatches need human inspection. These preliminary scores are not human-validated accuracy. Investigate the model config token-ID warnings and gather independently reviewed data before calibrating thresholds or treating classifications as reliable.
- **Evaluation labels:** No human-reviewed/adjudicated photos or route labels exist. Fill the unreviewed queue only with appropriately licensed photos and independent human review; do not treat model outputs as ground truth.
- **Dense retrieval:** Local Qdrant build and queries were tested. Remote Qdrant availability/failure handling remains covered only by unit tests.
- **Gemini:** no live request was made and no credential value was printed or used for a request; live generation needs a private key and quota.
- **Docker and n8n:** Docker is unavailable; Compose and workflow runtime execution remain unverified.
- **Human evaluation:** no independently labelled benchmark, annotation, adjudication, or accuracy report exists. Automated scenario checks are not a substitute.
- The curated KB contains only 22 selected records and is not a complete municipal rulebook. Unsupported items correctly remain unresolved.

## Safe continuation

The dataset, visual queue, test-split benchmark, and local API profile have been generated. License status remains `not_checked`; no permission or redistribution claim is made. The next step is human review of the visual queue and adjudication of the separate municipal and retrieval queues. Do not treat model outputs as annotations or use the held-out test split for prompt/model tuning. Retrieval and answer metric commands remain blocked until their cases are adjudicated.

Start the local text-capable application in two PowerShell terminals:

```powershell
# Terminal 1, from the project root
.\.venv\Scripts\Activate.ps1
python -m uvicorn service.app:app --port 8000

# Terminal 2, from the project root
Set-Location .\frontend
if (-not (Test-Path .env.local)) { Copy-Item .env.example .env.local }
npm.cmd ci
npm.cmd run dev
```

Open `http://127.0.0.1:5173`. For image inference, install `python -m pip install -e ".[vision]"`; the pinned SigLIP model downloads on first use into `HF_HOME` and then remains cached. For local dense retrieval, install `.[rag]`, set `QDRANT_LOCAL=true`, and run `python -m rag.retriever build`. Gemini remains opt-in and requires a privately configured key. When Docker is available, follow the Compose instructions in `README.md`.

The `.env` and frontend `.env.local` files in this workspace were copied from templates only; no credentials were inspected, printed, or used for a live request. The workspace is not a Git repository, so no Git status/diff is available and no commit was made.
