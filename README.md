# Higher average overlap can hide masks that miss defects on flagged industrial images

**Author:** Kai Fang  
**Affiliation:** Shanghai University of International Business and Economics, Shanghai, China

- **Main Paper (22 pages):** [`output/paper.pdf`](output/paper.pdf)
- **Supplementary Information (33 pages):** [`output/supplement.pdf`](output/supplement.pdf)
- **Numerical Summary Tables (108 CSVs):** [`output/tables/`](output/tables) and [`archive/output/tables/`](archive/output/tables)
- **Vector Figures (12 PDFs):** [`figures/`](figures)

---

## Overview

Industrial visual inspection separates raising an image-level alarm from showing where a defect lies. Across a DINOv2-B memory-bank pipeline evaluated on eight MVTec AD and VisA categories (780 defective and 422 normal images across 10 normal-reference splits), this study investigates why higher mean overlap can conceal masks that lose contact with defects entirely:

| Intervention contrast | Mean native Dice (pp) | Native contact (pp) | Strict overlap $Q(2/3)$ (pp) | Normal FAR (pp) |
|---|---:|---:|---:|---:|
| Matched-alarm tightening ($T - M$) | $+0.398$ | $-0.441$ | $+0.756$ | $0.000$ |
| Split reallocation ($C - M$) | $+0.503$ | $-3.172$ | $+2.444$ | $-1.236$ |
| Ordered calibration relaxation (loose $-$ strict) | $+2.412$ | $+11.749$ | $-3.015$ | $+4.887$ |
| Fixed-count reranking ($D - M$) | $-0.015$ | $+0.121$ | $-0.183$ | $0.000$ |

Key findings:
1. **Matched-alarm tightening ($T - M$)** lifts mean native Dice by $+0.40$ pp while cutting native pixel contact by $-0.44$ pp, dropping contact completely in 36 of 7,800 evaluations (28 unique images) and losing half-component coverage in 203 evaluations (154 unique images).
2. **Ordered calibration relaxation** lifts overall mean Dice by $+2.41$ pp through newly flagged defects while reducing strict native overlap ($\mathrm{Dice} > 2/3$) by $-3.015$ pp. Among shared alarms, fixed native mask area forces $90.39\%$ of summed overlap declines under arbitrary placement ($64.06\%$ at fixed working-grid cell count).
3. **Fixed-count reranking ($D - M$)** reusing the 39 calibration images in an expanded memory bank changes mean native Dice by $-0.015$ pp, confirming that calibrated mask-area variation dominates spatial ranking in this pipeline.

---

## Reproducing All Tables, Figures, and PDFs

Everything in this repository rebuilds offline on CPU from the included derived counts—no GPU inference or dataset downloads are required.

```bash
python -m pip install -r requirements.txt
python make.py
```

Optional targets:
- `python make.py --analysis-only` — run all 25 unit tests, regenerate all CSV summary tables, verify supplementary table precision, and redraw all 12 vector figures (no TeX required).
- `python make.py --pdf-only` — typeset `output/paper.pdf` and `output/supplement.pdf` directly from the LaTeX sources and existing figures using `pdflatex`.

Tested with Python 3.11.9 (`numpy==2.4.6`, `pandas==3.1.2`, `scipy==1.17.1`, `matplotlib==3.11.2`) and MiKTeX `pdflatex`. Do not run Python with `-O`, as verification scripts rely on assertions.

---

## Repository Structure

- `paper.tex`, `supplement.tex`, `layout.tex`, `text/` — LaTeX manuscript sources, 12 Supplementary Notes, and 30 linked references.
- `code/` — Analysis, statistical resampling, geometric bound proofs, table verification (`check_tables.py`, `crosscheck.py`), and vector plotting scripts.
- `data/` — Derived evaluation counts and compact summary archives used to regenerate all main and supplementary results.
- `archive/` — Earlier stage (P1–P6) derived summaries and verification scripts.
- `figures/` — 6 main figures and 6 Extended Data figures (vector PDF).
- `output/` — Compiled `paper.pdf`, `supplement.pdf`, and generated CSV summary tables.

---

## Data & Licensing Note

All experiments are derived from the public industrial anomaly detection benchmarks [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad), [VisA](https://github.com/amazon-science/spot-diff), and [Real-IAD](https://huggingface.co/datasets/Real-IAD/Real-IAD), subject to their original academic licenses. No raw source images or pretrained model weights are distributed in this repository.
