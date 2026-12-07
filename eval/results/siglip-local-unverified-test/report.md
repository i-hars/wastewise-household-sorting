# Zero-shot visual benchmark — siglip-local-unverified-test-20261207T004100Z-76635e0a

- Model: `google/siglip-base-patch16-224` revision `7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed`
- Dataset: `unverified local dataset`; provenance unverified; held-out **test** split only; n=1260
- Top-1 accuracy: 0.6429
- Top-3 accuracy: 0.8889
- Macro F1: 0.6288
- Weighted F1: 0.6294
- Inference failures: 0
- Pending human review rows: 450
- Model load, process-cold: 30.794s
- Classification median, warm images: 2.020s

Source-folder labels have not been independently reviewed and dataset source/release are unverified; license status is not_checked. Similarity scores are ranking scores, not confidence. The review queue flags mismatches only and does not infer failure causes.

## Per-class results

| Category | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| cardboard | 0.9756 | 0.5970 | 0.7407 | 134 |
| e-waste | 0.7800 | 0.5235 | 0.6265 | 149 |
| glass | 0.8881 | 0.8944 | 0.8912 | 142 |
| metal | 0.3160 | 0.7630 | 0.4469 | 135 |
| organic | 0.8633 | 0.8276 | 0.8451 | 145 |
| paper | 0.7609 | 0.5469 | 0.6364 | 128 |
| plastic | 0.4577 | 0.6917 | 0.5509 | 133 |
| textile | 0.8457 | 0.9257 | 0.8839 | 148 |
| trash | 0.2000 | 0.0205 | 0.0373 | 146 |
