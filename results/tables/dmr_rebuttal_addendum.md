# Supplementary Analyses & Protocol Specifications (ICASSP 2027 Addendum)

Additional quantitative breakdowns and reproducibility specifications computed directly from the released runs and harness code (CPU-only, no new model inference).

---

## 1. Input Size, Token Overhead, Latency, and Compute-Matched Controls

All arms below run stock `Qwen3-VL-2B-Instruct` on the same 16 ColQwen2-retrieved pages (`n = 1173` per task, `image_max_pixels = 262,144`, mean `3,972` visual tokens across 16 pages). Text token counts are measured with the `Qwen3-VL-2B-Instruct` tokenizer by replaying the exact harness packer (`_build_memory_scratchpad`).

| Arm | Judge session | Visual tokens (mean) | Packed text chars (mean, MQAR / NIAH) | Packed text tokens (mean, MQAR / NIAH) | V-MQAR latency (s, Δ vs images) | V-NIAH latency (s, Δ vs images) | Strict accuracy Δ (V-MQAR / V-NIAH) |
|---|---|---:|---:|---:|---:|---:|---:|
| `images` (`pages`) | Luna (controls) | 3,972 | 0 / 0 | 0 / 0 | 1.538 (+0.000) | 1.251 (+0.000) | — |
| `+PDF` (`pdfmem`, top-16) | GPT-5.4 (Table 2) | 3,972 | 3,013 / 2,855 | 771 / 738 | — | — | +0.279 / +0.342 |
| `+OCR` (`ocrmem`, top-16) | GPT-5.4 (Table 2) | 3,972 | 3,966 / 3,687 | 1,063 / 1,010 (+~49 wrapper) | — | — | +0.134 / +0.157 |
| `+OCR` (`ocrmem`, top-16) | Luna (controls) | 3,972 | 3,966 / 3,687 | 1,063 / 1,010 (+~49 wrapper) | 1.459 (−0.079) | 1.242 (−0.009) | +0.139 / +0.155 |
| `+lexical-16` (`lex16n`) | Luna (controls) | 3,972 | 3,966 / 3,687 | 1,063 / 1,010 | 1.400 (−0.138) | 1.156 (−0.095) | +0.141 / +0.165 |
| `+random-16` (`rand16n`) | Luna (controls) | 3,972 | 1,682 / 1,698 | — | 1.403 (−0.135) | 1.224 (−0.027) | +0.049 / +0.020 |
| `+random char-matched` (`randcn`) | Luna (controls) | 3,972 | 4,312 / 4,004 | — | 1.501 (−0.037) | 1.305 (+0.054) | +0.067 / +0.054 |
| `+all OCR blocks` (`alln`) | Luna (controls) | 3,972 | 36,732 / 36,698 | — | 2.359 (+0.821) | 2.184 (+0.933) | +0.179 / +0.221 |
| `red boxes` (`hilite`, no text) | Luna (controls) | 3,972 | 0 / 0 | 0 / 0 | 1.378 (−0.160) | 1.214 (−0.037) | +0.005 / −0.030 |
| `crops` (reader density, no text) | Luna (controls) | 5,245 / 5,235 (+1,273 / +1,263) | 0 / 0 | 0 / 0 | 1.545 (+0.007) | 1.348 (+0.097) | +0.123 / +0.152 |
| `foreign` (Control 3, zero recall, leak-free `n=893/898`) | Luna (sweep) | 3,974 | 3,238 | — | 1.364 | — | +0.000 / −0.009 (`p=0.87/0.40`) |
| `foreign` (Control 3, full recall, `n=938/1025`) | Luna (sweep) | 3,974 | 3,238 | — | 1.364 | — | +0.019 / −0.017 (`p>0.08`) |

- **End-to-end latency:** Adding 16 OCR blocks (~1,112 / 1,059 text tokens including ~49-token instruction wrapper, +28% / +27% over 3,972 visual tokens) slightly *reduces* mean VLM latency (`−0.079s` V-MQAR, `−0.009s` V-NIAH) because grounded answers are shorter and more decisive. Offline CPU RapidOCR across all 1,173 documents (26,517 pages) ran at `4.6 pages/s` wall-clock across 96 CPU workers (`5,820s` total; amortized once per document).
- **Token- and compute-matched evidence:** `randcn` is longer and slower than `lex16n` (`4,312/4,004` vs `3,966/3,687` chars; `1.501s/1.305s` vs `1.400s/1.156s`) yet trails `lex16n` by `+0.073` / `+0.112` (`p < 10^{-8}`); `foreign` matches prompt structure, length, and compute yet yields `+0.000 / −0.009` at zero recall (`p=0.87/0.40`) and `+0.019 / −0.017` at full recall (`p>0.08`).

---

## 2. Appended Crops: Effective Resolution & Visual-Token Allocation

In the `crops` arm (`crop_scale="reader"`, see `src/eccv26/utils/memory_controls.py:crop_blocks`), each of the top-16 lexically selected OCR blocks is cropped from the rendered page with a 2% margin (`expand_ratio=0.02`) and **downscaled by the exact same factor `reader_scale_for_page` applied to its host page** (`image_max_pixels = 262,144`, median scale `0.347`).

- **No resolution bonus:** Across `18,736` crops on V-MQAR, median crop size after scaling is **`298 × 92 px`** (mean `273 × 140 px`, median area `25,920 px²`, ~10% of the `262,144 px²` page cap), matching the host page's pixel density.
- **Visual-token allocation:** Appending ~16 crops adds **`+1,273` visual tokens** on V-MQAR (`3,972 → 5,245`, +32.0%) and **`+1,263`** on V-NIAH (`3,972 → 5,235`, +31.8%), i.e., ~79 visual tokens per crop after Qwen3-VL ViT patch alignment, with `+0.007s` / `+0.097s` mean latency overhead.

---

## 3. OCR vs. PDF Gap Decomposition (Recognition Fidelity vs. Segmentation & Packing)

Combining `dmr_ocr_fidelity.md` (page-level and best-single-block recall) with exact harness replay of top-16 lexical packing over both stores (`n = 1173` per task; an item is counted recoverable when packed blocks from its page cover ≥90% of its tokens, matching the `dmr_selection_controls.md` stratification):

| Stage | Metric | V-MQAR (PDF → OCR) | V-NIAH (PDF → OCR) | Interpretation |
|---|---|---:|---:|---|
| 1. Page-level OCR recognition | Page token recall / item recoverable (≥0.90) | `1.000 → 0.825` / `1.000 → 0.624` | `1.000 → 0.818` / `1.000 → 0.615` | Pure OCR recognition errors lose **~38%** of gold items before any block selection |
| 2. Block segmentation & cap | Best-block token recall / item recoverable (≥0.90) | `1.000 → 0.762` / `1.000 → 0.529` | `1.000 → 0.758` / `1.000 → 0.525` | Segmentation / single-block cap removes an additional **~9–10%** of gold items |
| 3. Fixed top-16 lexical packing | Packed item recoverable (≥0.90) | `0.677 → 0.326` (**48.2%** retained) | `0.815 → 0.369` (**45.3%** retained) | OCR packs *more* text (`+894` chars / `1,063/1,010` vs `771/738` tokens), yet packed-evidence retention (**48.2% / 45.3%**) matches accuracy-gain retention (**48.0% / 45.9%**) |

The OCR deficit is therefore driven primarily by **recognition fidelity loss** (plus its downstream effect on lexical matching), not by block-budget starvation under the 16-block cap.

---

## 4. Confidence Intervals for $\Delta_{\text{OCR}} / \Delta_{\text{PDF}}$

Paired bootstrap over `n = 1,173` judged predictions per task (Table 2, GPT-5.4 session, `10,000` resamples, seed `42`):

- **V-MQAR:** $\Delta_{\text{OCR}} / \Delta_{\text{PDF}} = +0.1338 / +0.2788 =$ **48.0%**, 95% CI **`[40.7%, 55.7%]`**
- **V-NIAH:** $\Delta_{\text{OCR}} / \Delta_{\text{PDF}} = +0.1569 / +0.3419 =$ **45.9%**, 95% CI **`[38.5%, 52.8%]`**

---

## 5. Reproducibility Specifications

- **Lexical block scorer** (`src/eccv26/utils/exact_block.py:354-366`): Over all $N$ non-empty blocks on the 16 retrieved pages, text is NFKC-normalised, lowercased, and tokenised into `[a-z0-9]+` and CJK characters. For query token counts $\text{tf}_q(t)$ and block token counts $\text{tf}_b(t)$, each block is scored by
  $$\text{score}(q, b) = \sum_{t \in q \cap b} \text{tf}_q(t)\,\min\!\big(3,\,\text{tf}_b(t)\big)\,\left(\log\frac{1 + N}{1 + \text{df}(t)} + 1\right),$$
  selecting the top-16 blocks (ties broken by retriever page rank, then block reading order), each truncated to 300 characters and grouped by page number.
- **Control 2 normalisation** (`scripts/dmr_zero_recall_leakage.py:38-40`): Unicode `NFKC` normalisation, lowercasing, and collapsing any non-`[a-z0-9]` sequence to a single space before substring containment check across minimum gold lengths $\{4, 6, 8, 12\}$.
- **FoveDoc-Bench question generation:** Questions and reference answers were generated from candidate evidence blocks (1 block on 1 page for V-NIAH; 2 blocks on distinct pages for V-MQAR) using `gemini-3-flash-preview` with structured JSON output (`question`, `answer`, `answer_type`, `task_type`). Automated validation enforces non-empty question/answer, non-empty evidence list, valid `(page_id, block_id)` resolution against the source document, and exact substring matching of every `text_excerpt` against its source block. All 1,173 benchmark documents are strictly disjoint from auxiliary train/val QA pools.
- **LLM judges & calibration** (`results/tables/dmr_judge_calibration.md`): Main/external/lever comparisons were graded by `gpt-5.4`; later localization and recall controls were graded by `gpt-5.6-luna` (`medium` reasoning effort) after `gpt-5.4` became unavailable on the proxy. On `1,963` byte-identical predictions, the two judges agree on **98.8%** of strict verdicts (V-MQAR 99.1%, V-NIAH 98.5%, pooled $\Delta = -0.001$ `[-0.005, +0.004]`, McNemar $p = 1.0$). Every reported paired contrast is graded within a single judge session by a single model.
