# CHEAT IEEE Machine Learning Benchmark

> **Status:** Week 1 has started.

This repository contains the Week 1, Session 1 data-loading setup for the CHEAT dataset. It downloads the source JSONL files, extracts abstract text, removes empty and duplicate texts, and creates a reproducible 10,000-row sample. Model training, feature extraction, and exploratory analysis are not part of this session.

## Setup

From the repository root, create and activate a virtual environment, then install the dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Run the loader:

```powershell
python src\load_data.py
```

The script downloads source files into `data/raw/` when they are absent and writes `data/processed/cheat_10k.csv`. The output columns are `text`, `label`, and `subset`. It contains 5,000 human rows (label `0`) and 5,000 AI rows (label `1`): 1,667 generation, 1,667 polish, and 1,666 fusion rows. Sampling uses `random_state=42` and the script verifies the output counts and null values.

The upstream repository currently names its AI source files `ieee-chatgpt-generation.jsonl`, `ieee-chatgpt-polish.jsonl`, and `ieee-chatgpt-fusion.jsonl`; the loader stores those downloads locally using the shorter `ieee-generation.jsonl`, `ieee-polish.jsonl`, and `ieee-fusion.jsonl` names. Raw data is ignored by Git.

## References

- [CHEAT dataset repository](https://github.com/botianzhe/CHEAT)
- Base paper: [`papers/2304.12008v2_base_paper.pdf`](papers/2304.12008v2_base_paper.pdf)
