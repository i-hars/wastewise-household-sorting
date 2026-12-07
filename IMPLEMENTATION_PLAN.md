# WasteWise implementation plan

## Starting conditions

- The VS Code workspace is empty; this will be a new project with no imported code, data, model, or evaluation results.
- The available interpreter reports Python 3.15.2. The container target will remain Python 3.12 for broad dependency compatibility.
- Docker is not installed in the current environment. Local code and tests will be validated independently; container execution cannot be claimed unless a Docker runtime becomes available.
- No Gemini credentials will be read or assumed. Gemini calls will be opt-in and fail explicitly when `GEMINI_API_KEY` is absent.
- Model weights and municipal snapshots will not be committed. KB entries will be concise, source-linked records, and any source not directly verified will be marked unverified.

## Architecture and implementation choices

- Python package layout: `service/` (FastAPI), `agent/` (answer orchestration and optional Gemini), `rag/` (KB validation, ingestion, retrieval, optional Qdrant), `vision/` (optional CLIP adapter), `kb/` (route taxonomy and seed records), `eval/` (small deterministic smoke/metrics commands), and `n8n/`.
- FastAPI request/response models will validate city, uploads, size/type limits, routes, source evidence, and clarification status.
- One canonical route taxonomy will be shared across API and agent. The `unknown` route is the conservative outcome when city-specific evidence does not support a disposal decision.
- Retrieval will always filter to the selected city. A deterministic lexical implementation will support offline operation; Qdrant and multilingual dense embeddings will be optional extras and used when configured.
- The reasoning layer will not invent source URLs or override unsupported evidence. Gemini is an optional generation provider; a deterministic evidence-based path remains available without credentials.
- CLIP integration will be optional and lazy-loaded so installing/running the API does not require downloading large model weights. Missing optional dependencies/weights will be reported clearly.
- Docker Compose will describe the API and Qdrant; local setup will not require Docker. n8n will call the stable `/answer` API using a checked-in workflow export.
- Keep benchmark-like data separate from any runtime KB. No human annotation or model-accuracy claim will be made without real labeled evaluation.

## Stages and completion gates

1. **Foundation:** create packaging/configuration, route and API schemas, application entry point, health endpoint, upload validation, docs, and focused tests. Gate: API imports and tests pass.
2. **Official KB:** verify municipal source pages, document the sources/verification limits, create only supported seed records, and implement validation plus repeatable ingestion. Gate: every seed record has a city, route or unresolved status, official URL, and evidence.
3. **Retrieval:** implement city-isolated lexical search, optional Qdrant dense/hybrid search, and deterministic retrieval tests for both cities and multiple languages. Gate: cross-city results are impossible by construction and tested.
4. **Vision:** implement a lazy CLIP candidate adapter and upload-to-classify path. Gate: adapter tests cover validation and unavailable-model behavior; real model claims require actual weights and an image smoke test.
5. **Agent:** implement evidence-grounded answer construction, one focused clarification when route-changing details are missing, optional Gemini structured generation, bounded retries, rate-limit handling, and usage reporting. Gate: offline tests prove route/source grounding and conservative unknown behavior.
6. **Integration:** expose `/health`, `/classify`, `/retrieve`, and `/answer`; provide n8n workflow; add integration tests. Gate: local service request/response tests pass.
7. **Packaging and reporting:** add Docker files, setup/API/limitations documentation, development log, and current project status. Gate: run all feasible checks and list environmental blockers explicitly.

## Safety and scope rules

- Never retrieve across cities or emit a route absent from the canonical taxonomy.
- Only use source URLs contained in retrieved, source-validated records. Do not generate municipal claims from model memory.
- Hazardous, electrical, and ambiguous objects remain unresolved unless the cited city-specific evidence supports a route; ask one narrow question only when a missing fact can change that route.
- Preserve the user's response language (German, English, or Turkish) where possible.
- Do not create fake sample images, human labels, evaluation results, or performance claims.
- Do not overwrite or delete unrelated workspace content.

## Phase 2 — User-facing application status

1. **Audit baseline — complete:** inspected the project and required documentation; ran the existing tests before changes.
2. **Close API gaps — complete:** retained the endpoint contract, added evidence-backed Bonn banana-peel synonyms, exact-origin CORS configuration, and regression coverage.
3. **Frontend — complete:** created the localized accessible React/TypeScript/Vite/Tailwind client, including text and image inputs, previews, loading/errors, results, unknowns, clarifications, and source links.
4. **Serve and proxy — complete:** configured the local Vite `/api` proxy, configurable API target, and Docker/Nginx frontend reverse proxy.
5. **Verify — complete for available local services:** backend tests passed 42/42 on Python 3.12 and 3.15; frontend tests passed 6/6; lint and build passed. Live browser/API cases covered both cities, all three explanation languages, paper/cardboard, textile clarification, electrical waste, batteries, unknown chemical waste, corrupt image, and API outage. A 390px mobile viewport had no horizontal overflow.
6. **Document — complete:** updated setup, status, test results, and continuation steps in the project docs.

## Phase 2-time external gates (status later updated in Phase 3)

- The optional CLIP and Qdrant/embedding packages import, but CLIP weights and the embedding model are not cached and no Qdrant index is built. A valid PNG was rejected with an explicit HTTP 503 in offline model mode; real image recognition remains unverified.
- Gemini needs a private API key and available quota. No live request was made; no credential value was printed or used.
- Docker and n8n are unavailable for runtime verification. Compose YAML and workflow syntax checks do not substitute for starting those services.
- There is no independently human-labelled dataset, adjudication, or accuracy evaluation. No benchmark or model-performance claim is made.

## Phase 3 — multimodal pipeline completion and evaluation gates

1. **Audit — complete:** inspected vision, retrieval, agent, service, KB, evaluation, tests, configuration, and documentation; ran the prior baseline checks.
2. **Vision pipeline — implemented and smoke-tested:** use the Apache-2.0 Google SigLIP CLIP-family encoder pinned by `CLIP_MODEL`/`CLIP_REVISION`; preprocess and validate uploads; lazily reuse model/processor; generate normalized image/text embeddings and ranked category candidates. Scores are not confidence. On the public-domain banana-peel photo, the top label was organic, followed by unknown and textiles, so the complete flow conservatively asked for clarification rather than selecting a route.
3. **Grounded multimodal answer — implemented:** image candidates retrieve only within the selected city; route/source decisions require verified evidence and lexical relevance; competing evidence-backed routes ask one localized clarification; unavailable model errors remain explicit. Six real Bonn/Düsseldorf image `/answer` requests across English/German/Turkish returned `unknown` and evidence only from the selected city.
4. **Retrieval — implemented and locally exercised:** BM25 fallback, optional multilingual embedding + local Qdrant RRF, exact city filtering, verified records, optional CrossEncoder reranking, and logged fallbacks. Built and queried a 22-record local index; remote Qdrant remains unverified.
5. **Gemini — safe fallback implemented:** route/source remain fixed and expected LLM/provider errors fall back to deterministic localized text. Unit-tested with mocks; a live call was intentionally not made.
6. **Evaluation framework — prepared:** Pydantic schema and 22-case queue cover 11 topics in each city. No photos, ground-truth labels, or accuracy values were generated. `python -m eval.dataset` validates the queue; human review is still required.
7. **Verification and docs — complete after final checks:** complete Python 3.12/3.15 suites, compilation, retrieval validation/smoke, frontend tests/lint/build, dependency checks, real local Qdrant queries, and browser-to-API image upload were run. Exact outcomes are in `PROJECT_STATUS.md` and `DEVELOPMENT_LOG.md`.

### Remaining human/external gates

- Human annotators must add licensed photos, verify visible category and city-specific route/source, record route-changing clarifications, adjudicate disagreements, and mark cases reviewed before any calibration or accuracy report.
- The single real inference smoke test is not a quality evaluation: SigLIP's top category matched the image description but other candidates conflicted. Revise prompts/taxonomy or choose/train a better-permitted model only after reviewing a labeled set; do not lower or invent thresholds.
- Gemini live generation, remote Qdrant, Docker, n8n, and production deployment remain unverified. No paid API request or public deployment was performed.

## Phase 4 — visual dataset preparation and RAG/answer measurement

1. **Audit and local discovery — complete:** audited the existing evaluation modules and discovered 8,407 readable images in nine source folders. The candidate source URL/release are not verified for this tree; license status is `not_checked` and does not gate technical evaluation.
2. **Manifest and split policy — generated and verified:** preserve all nine folders, including distinct cardboard and paper; record source/release as unverified and license as `not_checked`; group SHA-256 exact duplicates for splits; keep dHash ≤4 candidates diagnostic-only. Seed-42 split counts are 5,884/1,263/1,260. Manifest, splits, summary, candidates, and SVG chart are under `data/processed/local-unverified-dataset/`.
3. **Zero-shot benchmark — completed, provisional:** the pinned nine-class SigLIP run processed the held-out test split (n=1,260), with 64.29% top-1 and 88.89% top-3 source-folder agreement, macro F1 0.6288, weighted F1 0.6294, and zero inference failures. The 450 mismatches need human image review; these are not confirmed label errors or human-verified accuracy. No prompt or threshold tuning occurred on test data.
4. **Independent annotation — generated, human-blocked:** the 8,407-row visual queue is pending; separate 22-case municipal disposal and retrieval queues also remain pending. Review/dispute/adjudication fields and validators are present. No human labels were created.
5. **RAG and answer benchmarks — blocked by adjudication:** retrieval and answer runners were attempted and refused to calculate metrics because there are no adjudicated cases. They compare BM25, visual+BM25, configured Qdrant hybrid/reranked retrieval, and the multilingual answer API only against adjudicated cases. Gemini remains opt-in; no live request was made.
6. **Performance and failure reporting — completed locally:** CPU profile used 12 deterministic test images and two repeats, exercising `/classify`, `/retrieve`, and `/answer` in both cities and all three languages. Latencies and limitations are documented in `docs/evaluation.md`; RSS/peak memory was unavailable because `psutil` is not installed. Failure queue and confusion analysis are documented in `docs/failure_analysis.md`.
7. **Verification — complete:** focused Phase 4 tests passed (17); full Python 3.12 and 3.15 suites passed (97 each); compileall, four retrieval smoke checks, knowledge-base validation, annotation-queue validation, frontend tests (6), lint, and production build passed. No fine-tuning, Gemini call, paid service, or original-image modification occurred. Exact outcomes are in `PROJECT_STATUS.md` and `DEVELOPMENT_LOG.md`.

### Remaining Phase 4 actions

- If exact dataset naming matters, confirm the local download source/version from user-held records. This is not required for local evaluation; do not make license or redistribution claims.
- Independently review the 8,407 visual cases and especially the 450 benchmark disagreements. The 86 dHash groups / 1,657 pairs are heuristics; do not exclude them or let them determine splits automatically.
- Have qualified annotators fill municipal and retrieval queues from current official city sources, adjudicate disagreements, and validate all JSONL before benchmarking.
- Once the relevant human labels are adjudicated, rerun retrieval and answer metrics; preserve the current visual test run as preliminary and keep its test data out of prompt/model decisions. Continue to report provenance fields as unverified/not checked unless confirmed from user-held records.
- If resuming the earlier S0-S3 comparison work, first restore/implement its runner and paired confidence-interval/statistical reporting. No S0-S3 runner or run artifacts were present in the audited workspace; Phase 4's point estimates do not substitute for that methodology.
