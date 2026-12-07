# Evaluation failure analysis protocol

## Current evidence

The local scanner found 8,407 readable images in nine source folders. The candidate Kaggle URL is not verified for this tree, and its release/version is unknown. License status is `not_checked`; no permission claim is made. The source-folder labels are not human-verified truth. The pinned SigLIP test-split run and its limits are summarized below; it does not estimate human-verified model quality. The previously documented public-domain banana-peel smoke inference belongs to Phase 3 and is not part of this benchmark.

The visual taxonomy preserves nine distinct labels, including separate `cardboard` and `paper`; these are source-folder categories, not municipal disposal routes. Three exact cross-category duplicates were found and are grouped by SHA-256. The dHash threshold ≤4 flags 86 heuristic groups / 1,657 candidate pairs, including 59 cross-label groups and one 124-image group. These large, cross-label components suggest transitive dHash grouping may be over-inclusive, but the false-positive rate is unknown without visual adjudication; it is diagnostic only and does not affect splits. With exact duplicates only, 5,884 / 1,263 / 1,260 images fall into train / validation / test for seed 42. Forty heuristic groups / 778 candidate pairs cross split boundaries, so review candidates before drawing conclusions. These observations do not replace manual review or upstream capture/session metadata.

## Preliminary test-split findings (2026-12-07)

The pinned `google/siglip-base-patch16-224` revision `7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed` processed all 1,260 held-out test images and returned nine ranked category candidates for each image, with zero inference failures. Against the unreviewed source-folder labels, top-1 agreement was 64.29%, top-3 agreement 88.89%, macro F1 0.6288, and weighted F1 0.6294. The 450 mismatches are in the pending review queue. They are model/source-label disagreements only; no cause has been assigned and no human labels have been inferred.

The largest observed off-diagonal pairs are:

| Source-folder label | Predicted label | Count |
|---|---|---:|
| trash | metal | 85 |
| e-waste | metal | 66 |
| paper | plastic | 29 |
| cardboard | plastic | 26 |
| metal | plastic | 25 |
| trash | e-waste | 21 |
| plastic | metal | 20 |
| trash | plastic | 16 |
| paper | metal | 13 |
| plastic | glass | 13 |

These are inspection priorities, not validated model failure causes: the folder label may be incomplete, the image may contain multiple materials, or the model may be wrong. Inspect the paired source images and preserve reviewer findings separately from model output. In particular, the `trash` class has source-label precision 0.20, recall 0.0205, and F1 0.0373; `metal` has precision 0.3160, recall 0.7630, and F1 0.4469. Do not tune prompts or thresholds on this test split.

One recorded example is `new-dataset-trash-type-v2/cardboard/cardboard110.jpg`: its source-folder label is `cardboard`, while the model ranked `metal` (0.4999), `paper` (0.4976), and `cardboard` (0.4884). These are normalized ranking scores, not confidence; the example remains pending human inspection.

The benchmark ran on CPU: model initialization 30.79 seconds, first classification 3.29 seconds, warm per-image median/p95 2.020/2.513 seconds, and 2,359.9 seconds total wall time. The separate 12-image API profile had CPU model initialization 11.09 seconds; `/classify` and `/answer` median latencies were 1.285 and 1.284 seconds, while `/retrieve` median was 0.00361 seconds. All 24 profiled answers were `unknown`; 18 contained city-matched evidence and six had none. Gemini calls were zero. Memory RSS/peak could not be collected because `psutil` was unavailable.

Transformers logged non-fatal warnings for cached SigLIP BOS/EOS token IDs outside the declared 32,000-token vocabulary. Inference completed, and the tokenizer's observed IDs were in range, but investigate this config discrepancy before making model-quality claims.

## Required review when results exist

1. Check scan exclusions and category counts against the extracted folder tree. Investigate unexpected formats, corrupt images, unmapped folders, and class imbalance before running inference. Do not infer the source URL or release/version from folder names, or make claims about licensing.
2. Verify exact duplicate records and review the dHash candidate report. The heuristic is not a duplicate label or split key; visually inspect representative within- and cross-category pairs. No source-session metadata is available to detect all capture leakage.
3. Use only the held-out test split for final reported model results. Any prompt, model, or threshold changes belong on validation data. Do not select or tune a decision threshold from the test split.
4. Inspect the saved `failures.jsonl`, `predictions.jsonl`, per-class report, and confusion matrix. Assign failure causes only after a human has viewed the image. Keep the model's ranked labels/scores and human assessment distinct.
5. For RAG, inspect missing relevant documents, city contamination, irrelevant evidence, duplicate sources, and whether the retrieved official excerpt actually supports the selected route. Measure retrieval relevance only from adjudicated query judgments.
6. For answers, inspect route/source mismatches, unsupported routes, missing or excessive clarification, unknown handling, language mismatch, and evidence-city contamination. A matching route without appropriate official evidence is not a grounded success.
7. Separate API/model failures from classification or answer errors. Report failures and denominators; do not silently drop errors or count unavailable configurations as successful fallbacks.
8. Track latency by cold model initialization and warm requests separately. Local repeated-image timing is an environment-specific profile, not a service-level guarantee.

## Conservative product behavior

The vision model proposes visual categories only. It must not choose municipal disposal routes. The selected city filters retrieval before evidence is used. If candidate materials lead to different evidence-backed routes, request one route-changing fact; if official evidence is insufficient, return `unknown`. Do not calibrate or relax this behavior using unreviewed source-folder labels.

## Reporting gate

Publish no accuracy, confidence, or human-validation claim until the report identifies the verified-or-unverified dataset provenance, local scanned counts, split seed and exact-duplicate method, model ID/revision, prompts, environment, inclusion/exclusion rules, annotation status and sample size, metrics, and inspected failure examples. Any human-reviewed result must identify reviewer/adjudication status and distinguish visual-material labels from city-specific disposal ground truth.
