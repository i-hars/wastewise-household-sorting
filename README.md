# WasteWise

WasteWise is a multilingual household-waste sorting application for Düsseldorf and Bonn. Its React web app sends a text description and/or photo to a FastAPI service, which returns one canonical route backed by city-filtered official guidance, asks a narrow follow-up when a missing fact changes the route, and abstains when curated evidence is insufficient.

## What is implemented

- FastAPI endpoints: `GET /health`, `POST /classify`, `POST /retrieve`, and `POST /answer`.
- Responsive React + TypeScript + Vite + Tailwind web app with English, German, and Turkish UI/answer-language selection, image drop/upload/preview, service status, and evidence-backed results.
- Same-origin `/api` proxy in Vite development and the Nginx frontend container; direct cross-origin API access is limited to explicit `CORS_ORIGINS` entries.
- A canonical route vocabulary and validated source records with city-specific official-domain checks.
- City-scoped BM25 retrieval with German/English/Turkish item terms; optional multilingual sentence-transformer embeddings, Qdrant reciprocal-rank fusion, and an opt-in cross-encoder reranker. Dense-service failures fall back to BM25.
- A lazy CLIP-family image/text embedding pipeline with EXIF-aware preprocessing, bounded upload validation, normalized cosine ranking, and top-k candidates. The default is pinned Google SigLIP; model scores are not calibrated confidence and cannot independently choose municipal routes.
- Optional Gemini explanation generation using structured JSON, fixed route/source allowlists, bounded retries for transient errors/rate limits, and reported token counts.
- A compact seed knowledge base paraphrased from checked AWISTA Kommunal Düsseldorf and bonnorange Abfall-ABC pages. It is not a complete municipal rulebook.
- A Pydantic evaluation dataset schema and a 22-row, both-city municipal/retrieval annotation queue. A nine-category visual dataset pipeline and preliminary SigLIP test-split report are available; folder-label agreement is not human-verified accuracy.
- n8n workflow export and Docker Compose definitions for the API, frontend, Qdrant, and n8n.

## Local setup (Windows PowerShell)

Use Python 3.12 (the Docker target). The project metadata currently accepts Python 3.12 through 3.15; the active workspace interpreter used during development may be newer than the container target.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[test,vision]"
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
python -m kb.build_kb
python -m uvicorn service.app:app --port 8000
```

In another PowerShell terminal, install and run the web app:

```powershell
Set-Location .\frontend
if (-not (Test-Path .env.local)) { Copy-Item .env.example .env.local }
npm.cmd ci
npm.cmd run dev
```

Open [http://127.0.0.1:5173](http://127.0.0.1:5173). The Vite `/api` proxy forwards requests to `http://127.0.0.1:8000` by default. To use another backend, set `VITE_BACKEND_TARGET` in `frontend/.env.local`; set `VITE_API_BASE_URL` only when intentionally bypassing the proxy. The browser sends multipart form data to `/answer` (question, city, language, optional image), which is the existing backend contract.

Check the API independently:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

The `.env` file is private and ignored by Git. Leave Gemini disabled unless you intentionally configure a key and accept the API's usage/cost. No key is required for image inference, retrieval, or deterministic answers; first image inference downloads the configured model if it is not already cached.

`WW_DATA` stores the materialized KB and local Qdrant files. `HF_HOME` selects the Hugging Face model cache; the local template defaults it under `data/huggingface`, while Docker mounts a persistent cache at `/cache/huggingface`. `CORS_ORIGINS` is a comma-separated allowlist of exact HTTP(S) origins (no wildcards, credentials, or paths); the Vite proxy and Docker Nginx proxy are same-origin and do not require browser CORS.

### Optional Qdrant + multilingual embeddings

To run a local embedded Qdrant index:

```powershell
python -m pip install -e ".[rag]"
python -m rag.retriever build
```

Set `QDRANT_LOCAL=true` in `.env` and restart the API to use the local vector index. Without it, the API uses its deterministic lexical retriever. To use a remote Qdrant instance, set `QDRANT_URL` (and `QDRANT_API_KEY` if needed) instead. Then build/upsert the collection using the same model configuration:

```powershell
python -m rag.retriever build
```

The multilingual embedding model (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, Apache-2.0) is downloaded on first use and cached below `HF_HOME`. The Qdrant collection is upserted; an existing collection is not deleted automatically. Set `RERANKER_MODEL` only when an appropriate model and its license have been reviewed; reranking is off by default.

### CLIP-family image embeddings

```powershell
python -m pip install -e ".[vision]"
```

`CLIP_MODEL` defaults to `google/siglip-base-patch16-224` at revision `7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed` (Apache-2.0). SigLIP is a CLIP-family image/text encoder; the Hugging Face `AutoModel`/`AutoProcessor` interface also supports compatible CLIP checkpoints. The model and tokenizer are loaded lazily and reused, with CPU inference by default and CUDA when available. `HF_HOME` controls the cache; Windows without Developer Mode may store duplicate cache files instead of symlinks.

The pipeline compares normalized image and text embeddings against nine fixed English waste-category prompts and returns `CLIP_TOP_K` candidates. Its normalized cosine values are ranking scores, not probabilities or calibrated confidence. There is deliberately no score threshold: no manually verified waste-photo dataset exists to calibrate one. Candidates only guide exact-city retrieval; routes and source URLs come from verified municipal records. When candidate evidence supports different routes, the answer is `unknown` with one clarification question. If the optional dependencies, model files, or model-compatible outputs are unavailable, image requests return HTTP 503 rather than claiming success.

### Optional Gemini

Set `GEMINI_API_KEY` privately and `ANSWER_USE_GEMINI=true`. Gemini is used only to phrase an explanation from the selected official excerpt; route and source URL are fixed by the retrieval result and validated against the model response. Calls are bounded to three attempts by default. Invalid responses and expected provider errors are logged and fall back to the fixed localized explanation. Usage counts are returned when Google's response includes them. Tests mock Gemini; no paid or live API request was made.

### Evaluation data and human review

The dataset schema is `EvaluationCase` in `eval/dataset.py`. The checked-in `eval/annotation_queue.jsonl` has 11 coverage topics per city (household, packaging/plastics, paper/cardboard, organic, glass, textiles, electrical equipment, batteries, hazardous waste, ambiguous, unknown). It contains no photos, ground-truth labels, or claimed municipal sources. Validate it or print the JSON Schema:

```powershell
python -m eval.dataset
python -m eval.dataset --schema
```

Only add real photos with a documented license and human-verified visual category, route, official source, and clarification status. A single smoke photo or model output is not a reviewed benchmark. The legacy `eval/annotation_queue.jsonl` continues to use `annotation_status: unreviewed`; the Phase 4 visual, municipal, and retrieval schemas use explicit pending/reviewed/disputed/adjudicated/excluded states and are documented below.

### Phase 4 dataset and evaluation

The local tree at `data/external/new-dataset-trash-type-v2/new-dataset-trash-type-v2/` currently contains 8,407 readable images across nine distinct folders: cardboard (893), e-waste (993), glass (948), metal (901), organic (967), paper (853), plastic (891), textile (985), and trash (976). The candidate Kaggle URL is retained as unverified for this tree; its exact release is not established. Dataset license status is `not_checked` by design, and no redistribution permission is claimed. This does not block local technical evaluation.

The preparation pipeline preserves all nine folder categories, including separate cardboard and paper labels. SHA-256-identical files are grouped together for splitting; dHash distance ≤4 is reported only as a heuristic candidate set and does not change split assignment. The scan found three exact cross-category duplicate pairs and 86 dHash candidate groups / 1,657 pairs. Exact-only grouping gives deterministic seed-42 split sizes of 5,884 train, 1,263 validation, and 1,260 test images; 40 heuristic groups / 778 candidate pairs cross split boundaries. The manifest, split file, summary, near-duplicate candidates, and split chart are in `data/processed/local-unverified-dataset/`. Original images were not changed.

A pinned `google/siglip-base-patch16-224` zero-shot run completed on all 1,260 held-out test images, with nine separate prompts. It produced 64.29% top-1 and 88.89% top-3 agreement with source-folder labels, macro F1 0.6288, and weighted F1 0.6294; there were zero inference failures and 450 source-label/model disagreements queued for human inspection. These are **preliminary folder-label agreement values only**: the source/release is unverified and labels have not been independently reviewed. The model's scores are not calibrated confidence, and the result is not municipal routing accuracy. Results are in `eval/results/siglip-local-unverified-test/`.

The local API profile used 12 deterministic test images, two repeats, both cities, and all three languages. On CPU, model initialization took 11.09 seconds; median `/classify`, `/retrieve`, and `/answer` latencies were 1.285 s, 0.0036 s, and 1.284 s, respectively. All 24 `/answer` calls returned `unknown`; 18 had non-empty evidence, all restricted to the selected city, while six had no evidence. Gemini calls were zero. RSS/peak memory was unavailable because `psutil` is not installed. No fine-tuning or paid service was used.

Read [docs/evaluation.md](docs/evaluation.md) for the recorded hashes, grouping policy, provenance status, annotation gates, and commands. Review [docs/failure_analysis.md](docs/failure_analysis.md) before interpreting future results.

Preparation and the full visual review queue have already been generated. To reproduce the preparation from the project root (existing outputs are protected from overwrite):

```powershell
.\.venv312\Scripts\python.exe -m eval.prepare_dataset
```

Validate the existing visual queue before annotation:

```powershell
.\.venv312\Scripts\python.exe -m eval.annotation_queue validate --visual eval/visual_annotation_queue.jsonl
```

The 8,407-row visual queue remains pending; the 450-row benchmark mismatch queue is a focused inspection aid, not a set of confirmed label errors. The 22 municipal and 22 retrieval cases also remain pending. The retrieval and answer metric runners refuse to run without adjudicated labels. Outputs are protected from accidental overwrite unless `--replace` is supplied. Do not redistribute images or claim permission based on this technical evaluation. Full commands and limits are in [docs/evaluation.md](docs/evaluation.md).

## API examples

Text-only answer (multipart form, also accepted by n8n):

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/answer `
  -ContentType "application/x-www-form-urlencoded" `
  -Body @{ question = "Where should a banana peel go?"; city = "duesseldorf"; language = "en" }
```

Retrieval:

```powershell
$body = @{ query = "Batterien und Akkus"; city = "bonn"; limit = 5 } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/retrieve `
  -ContentType "application/json" -Body $body
```

`/answer` also accepts JSON with `question`, `city`, optional `language` (`auto`, `de`, `en`, `tr`), and optional base64-encoded `image_base64`. `/classify` accepts multipart form data with one `image` file.

Answer shape:

```json
{
  "item": "banana peel",
  "route": "organic_waste",
  "explanation": "The city's official guidance supports this disposal route for the described item. Check the linked source for handling details.",
  "source_url": "https://www.awista-kommunal.de/abfall-abc/obstrest",
  "evidence": [
    {
      "doc_id": "dus-fruit-scraps",
      "city": "duesseldorf",
      "title": "Obstreste",
      "source_name": "AWISTA Kommunal Düsseldorf Abfall-ABC",
      "source_url": "https://www.awista-kommunal.de/abfall-abc/obstrest",
      "excerpt": "Obstreste gehören in Düsseldorf zum Bioabfall und können auch selbst kompostiert werden.",
      "route": "organic_waste",
      "verified": true
    }
  ],
  "clarification_needed": false,
  "clarification_question": null,
  "language": "en",
  "usage": null
}
```

`route` is always exactly one canonical ID from `kb/routes.py`. Unresolved requests use `unknown`; no municipal URL is synthesized. When a question is needed to choose the route, the response uses `unknown`, includes one follow-up, and links the relevant official evidence record.

## Sources and knowledge-base maintenance

The seed records contain concise paraphrases, not page snapshots. Source URL and page title were checked against the live pages on 2026-12-06 using web retrieval:

- Düsseldorf: [AWISTA Kommunal Abfall-ABC](https://www.awista-kommunal.de/abfall-abc) and category pages linked from it.
- Bonn: [bonnorange Abfall-ABC](https://www.bonnorange.de/service/privatpersonen/abfall-abc) and category pages linked from it.

Recheck recorded source links (the verifier reports status/title and does not save page content):

```powershell
python -m kb.scrape --check
```

Review current municipal pages before adding a rule. Add a short paraphrase, exact page URL, city, route, item terms, and verification date to `kb/seed_records.json`. Validate the seed and runtime records with:

```powershell
python -m rag.retriever validate
python -m kb.build_kb
```

`kb.build_kb` will not overwrite a different existing `data/knowledge.json`; inspect that runtime file before replacing it if the curated seed changes, then explicitly run `python -m kb.build_kb --replace`. Source verification means that the page was reachable and the listed rule was reviewed at the recorded date; it is not legal advice or a guarantee municipal guidance has not changed. The seed set covers only selected items, and handling details can depend on contamination, packaging status, collection point, size, or local schedule.

## Testing

```powershell
python -m pip install -e ".[test]"
python -m pytest
python -m compileall -q service agent rag kb vision eval
```

Automated tests use curated source records and mocked model outputs; they do not measure real-world recognition accuracy. A separate real SigLIP smoke test is documented below and is not an accuracy evaluation. To repeat it, install the optional vision dependencies, allow the pinned model to download, and provide an appropriately licensed photo. Gemini integration requires the user's key/quota and was not live-tested.

Frontend tests, lint, and production build:

```powershell
Set-Location .\frontend
npm.cmd ci
npm.cmd test
npm.cmd run lint
npm.cmd run build
```

Frontend upload size defaults to the API's 10 MiB limit. If changing `MAX_IMAGE_BYTES`, also set `VITE_MAX_IMAGE_BYTES` (or the Docker build argument) to the same value.

Latest Phase 3 verification is recorded in `PROJECT_STATUS.md` and `DEVELOPMENT_LOG.md`. It includes a real inference smoke test using the pinned SigLIP model and a public-domain Wikimedia Commons banana-peel photograph. The top candidates were organic (0.5508), unknown (0.5222), and textiles (0.4966); the full `/answer` flow returned `unknown` and asked whether it was food waste or textiles rather than claiming a route. The first local request took 21.30 seconds including model initialization; a warm request took 1.71 seconds. These are one-machine observations, not accuracy or latency guarantees.

## Docker / n8n

Docker must be installed and running. The web app is served at `http://127.0.0.1:5173`; its Nginx `/api` proxy forwards to FastAPI. By default, Docker Compose uses the offline lexical retriever, so the website works without downloading an embedding model or building an index.

```powershell
docker compose up -d --build
docker compose ps
Invoke-RestMethod http://127.0.0.1:5173/api/health
```

To enable Qdrant hybrid retrieval, set `WW_QDRANT_URL=http://qdrant:6333` in the private root `.env`, rebuild/start Compose, then run `docker compose exec api python -m rag.retriever build`. The first index build downloads the multilingual embedding model and upserts the curated records; keep the API and build command on the same model configuration. Set `INSTALL_MODELS=false` and leave `WW_QDRANT_URL` empty for a smaller lexical-only API image. CLIP weights are still loaded lazily at first image classification. Compose uses persistent volumes for Qdrant, Hugging Face cache, and n8n. Import `n8n/wastewise_agent.json` in n8n, activate it, and POST `question`, `city`, optional `language`, and optional binary `image` to `/webhook/wastewise`. Do not expose this development Compose configuration publicly without adding authentication, TLS, and production secrets management.

## Limitations and honest status

- The seed KB is intentionally small; unsupported items return `unknown`, not a guessed municipal route.
- English/Turkish retrieval relies on curated synonyms. Evidence excerpts are German because the official seed sources are German.
- The frontend does not show confidence. The unreviewed-dataset SigLIP result has 450 source-folder disagreements on the held-out split; causes are unknown pending image review. There is no human-reviewed waste-photo evaluation or calibrated threshold. Do not treat the current visual taxonomy as production-quality.
- Local Qdrant dense retrieval has been exercised against the seed records. Remote Qdrant, Gemini live calls, n8n execution, and Docker startup remain unverified. Docker is unavailable in the current environment.
- The 8,407 visual cases and 22 municipal/retrieval cases remain pending human review/adjudication. Preliminary model agreement and local latency are reported, but no human-validated accuracy, independently adjudicated disposal labels, or municipal answer-quality metric is claimed.
- Hazardous and ambiguous waste should be checked with the cited municipal service if the specific item is absent from the seed.

See [PROJECT_STATUS.md](PROJECT_STATUS.md), [DEVELOPMENT_LOG.md](DEVELOPMENT_LOG.md), and [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) for implementation gates and observed checks. Phase 4 evaluation methodology and current data blockers are in [docs/evaluation.md](docs/evaluation.md) and [docs/phase4_audit.md](docs/phase4_audit.md).

