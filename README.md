# Dataset and analysis code for the comparative evaluation of quality, factual accuracy, and readability of large language model responses to childhood vaccination questions

Version 1.0.0

## Study and data
This repository contains coded research data and analysis scripts for a comparative evaluation of 100 archived English-language responses to 25 childhood vaccination questions across ChatGPT, DeepSeek, Gemini and Grok. Responses were collected in April–May 2026. Exact collection dates and underlying model versions were not authenticated. These responses are research observations, not clinical recommendations.

The original quality dataset contains 800 ratings. The primary analysis uses 696 ratings; sensitivity analyses use 600 and 700 ratings. Eight item scores (D1–D8; each 1–5) and Global Quality Scale scores are retained. R3 ratings are excluded from all analytic subsets; four R4 ratings with uncertain question mapping are excluded from the primary subset. The accuracy dataset contains 698 units, of which 653 are factual; 480 were classified as fully accurate at consensus. There are 218 attribution records. Independent and consensus assessment codes are retained. The original identifiable evaluation forms, assessor identity key and private adjudication notes are not included. The `consensus_reason` field is intentionally blank. The study team confirmed permission for coded data sharing.

## Repository contents
| Path | Contents |
| --- | --- |
| `PLOS_Stage1_Lock/` | Coded source data; response text, ratings, factual units and source judgments |
| `PLOS_Stage2/` | Quality assessment, reliability, mixed-effects models and sensitivity results |
| `PLOS_Stage3/` | Readability metrics, alternative sentence rules and comparison with original calculations |
| `PLOS_Stage4/` | Accuracy, source attribution, agreement and association results; selected source verification records |
| `PLOS_Stage5/` | Platform provenance and descriptions of scoring variables |
| `S1_Text.docx` | Reduced original analysis input: tables A, B and L; unused tables contain placeholders |
| `DATA_DICTIONARY.csv` | File-specific variable definitions, storage types and observed categories |
| `FILE_INDEX.csv` | CSV inventory and dimensions |
| `reproduce.py` | Reproduction workflow; generates intermediate archives automatically |
| `run_stage2.py`, `run_stage3.py`, `run_stage4.py`, `verify_stage2.py`, `verify_stage3.py`, `build_stage6.py` | Analysis, arithmetic checks, figure and table generation |
| `REPRODUCTION_CHECKS.csv` | Results of numerical comparisons with frozen outputs |
| `SOURCE_ARCHIVE_HASHES.json` | Historical hashes of the incoming stage ZIPs; the duplicates are not distributed |
| `CITATION.cff`, `RIGHTS.md`, `LICENSE-*.txt` | Citation metadata and rights information |

CSV files use UTF-8 (some with BOM). Literal `NA` in the categorical factual-unit fields means nonfactual, not a missing value; use `keep_default_na=False` for these fields. Empty numerical cells indicate unavailable values. `question` is the matched block across platforms. `response_id` joins response and factual-unit records; source records join by `Parent claim ID` and `Response ID`. Study-specific item descriptions are paraphrased; original DISCERN materials are linked in RIGHTS.md.

## Reproduction
Use Python 3.13.5, with the pinned dependencies in `requirements.txt`. From an extracted repository directory:

```sh
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python reproduce.py --output ../vaccination_reproduction
```

Choose a new output directory outside the repository. The workflow validates stage manifests, reconstructs the five intermediate ZIPs, runs Stage 2 and its verification, runs Stage 3 and its verification, runs Stage 4, and creates Stage 6 tables and figures. It cascades successful reruns into downstream inputs by default. Use `--snapshot` to reproduce each stage against frozen upstream results or `--skip-figures` to omit visual output. The `comparison.csv` report uses numeric tolerances of rtol 1e-8 and atol 1e-10 and exact comparison for categorical values. Historical source hashes and package versions in `environment.json` refer to original analysis runs, not the repackaged files. Current file integrity is established by the per-stage manifests and `MANIFEST_SHA256.csv`.

Independent human source verification, historical data collection, rater assessments and adjudication are not automatically regenerated. Archived source verification records are retained as observations. Minor plot appearance may vary with installed fonts. This repository does not assert independent external replication or that the historical input collection can be repeated with the same model versions. See `REPRODUCTION_CHECKS.csv` for verified results.

## Citation and rights
Cite the Zenodo record DOI once assigned; cite the associated article when available. See `CITATION.cff` and `RIGHTS.md` for metadata and scope of intended licenses. No DOI is represented as assigned before deposition.
