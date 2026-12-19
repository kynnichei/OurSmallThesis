# OurSmallThesis — NLI verification of drug–drug interaction claims

Code, data and results for our undergraduate thesis. A generated answer about a drug–drug interaction (DDI) is checked against a reference sentence from the DDI-2013 corpus with natural language inference (entailment / contradiction / neutral). We compare four models in a 2×2 design:

|             | Whole answer (holistic) | Atomic claims (atomic) |
|-------------|-------------------------|------------------------|
| **BiLSTM**     | Holistic BiLSTM         | Atomic BiLSTM          |
| **PubMedBERT** | Holistic PubMedBERT     | **Atomic PubMedBERT** (final model) |

The `app/` folder holds a demo of the final model (see `app/README.md`).

---

## Folder structure

```
OurSmallThesis/
├── app/                  Gradio demo of the final model
├── atomic_pubmedbert/    final model, used by the app (weights via Git LFS)
├── data/
│   ├── DDICorpus - extratc here.zip    DDI-2013 corpus
│   ├── all csv - extract here.zip      generated NLI data (holistic + atomic)
│   ├── manifest/         drug pairs per split (output of notebook 0)
│   ├── audit/            annotation sheets, adjudication and IAA report (notebook 2b)
│   ├── model/            saved models, one folder per model (read by 4b)
│   ├── vocab.json        BiLSTM vocabulary (notebook 3)
│   └── embed_matrix.npy  BioWordVec embedding matrix (notebook 3)
├── notebooks/            pipeline notebooks 0 → 4b
├── outputs/
│   ├── figures/          training curves, val confusion matrices, Optuna plots
│   ├── reports/          tuning logs, Optuna studies, best hyper-parameters
│   ├── test_full/        test results, normal + mixed answers
│   └── test_regular/     test results, normal answers only
├── .env.example
└── requirements.txt
```

How this maps to the required structure:

| Required    | In this repo |
|-------------|--------------|
| `data/`     | `data/` (extract the two zips first, see below) |
| `src/`      | `notebooks/0_*` to `notebooks/4b_*` (the pipeline) |
| `models/`   | `data/model/` and `atomic_pubmedbert/` |
| `notebooks/`| `notebooks/` |
| `outputs/`  | `outputs/` |

---

## Installation

Tested with **Python 3.12.7** on Windows with a CUDA GPU.

```powershell
git clone https://github.com/kynnichei/OurSmallThesis.git
cd OurSmallThesis
git lfs pull                         # downloads the atomic_pubmedbert weights

py -3.12 -m venv .venv
.\.venv\Scripts\activate
```

For a GPU, install the CUDA build of PyTorch 2.11.0 first (pick the command for your CUDA version at https://pytorch.org/get-started/locally/). The default PyTorch package on PyPI runs on CPU only.

```powershell
pip install -r requirements.txt
python -m ipykernel install --user --name thesis
```

Then open the notebooks with the `thesis` kernel.

## Configuration

Copy `.env.example` to `.env` and fill in a Gemini API key:

```
GEMINI_API_KEY=your-key
```

Only notebook 1 and the app call Gemini. Every other notebook runs without a key.

## Data

Extract both zips **into `data/`** so that the files land directly in it:

| Zip | After extracting |
|-----|------------------|
| `data/all csv - extract here.zip`   | `data/holistic_*.csv`, `data/atomic_*.csv`, `data/test_split.csv` |
| `data/DDICorpus - extratc here.zip` | `data/DDICorpus/Train/`, `data/DDICorpus/Test/` |

Windows' "Extract All" puts the files in a new subfolder by default. If that happens, move the contents up into `data/`.

External resources:
- **DDI-2013 corpus** (Herrero-Zazo et al., 2013), included as a zip.
- **BioWordVec** (`BioWordVec_PubMed_MIMICIII_d200.vec.bin`, ~13 GB). Notebook 3 downloads it to the repo root. Only needed to rebuild `vocab.json` and `embed_matrix.npy`, which are already in `data/`.
- **PubMedBERT** (`microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext`), downloaded from Hugging Face by notebook 4a.

## Models

Notebook 4b loads the models from `data/model/{model_name}/`.

| Model | Where |
|-------|-------|
| `holistic_bilstm`, `atomic_bilstm` | `data/model/` (in the repo) |
| `atomic_pubmedbert` | `atomic_pubmedbert/` (Git LFS). Copy the folder into `data/model/` before running 4b |
| `holistic_pubmedbert` | too large for GitHub: download from **[LINK]** into `data/model/holistic_pubmedbert/` |

Each folder has a `model_info.json` with the configuration, tuned hyper-parameters, validation scores and training history.

---

## Running the pipeline

Run the notebooks from the `notebooks/` folder, in this order. All paths are relative to it.

| # | Notebook | What it does | Writes |
|---|----------|--------------|--------|
| 0 | `0_ExtractData` | Parses the DDI corpus into drug pairs; train/val split by document | `data/manifest/` |
| 1 | `1_AugmentResponses` | Generates entailment / contradiction / neutral answers per pair with Gemini, plus mixed-label answers for half of test; validates and filters them | `data/holistic_*.csv`, `data/test_split.csv` |
| 2 | `2_Atomisation_patched` | Splits every answer into atomic claims (scispaCy) | `data/atomic_*.csv`, `data/holistic_*_clean.csv` |
| 2b | `2b_LabelAudit` | Manual labels for the atoms of the mixed test answers (3 annotators), inter-annotator agreement | `data/audit/`, `data/atomic_test_final.csv` |
| 3 | `3_BuildBioWordVecVocab` | Builds the BiLSTM vocabulary and BioWordVec embedding matrix | `data/vocab.json`, `data/embed_matrix.npy` |
| 4a | `4a_TrainTune` | Tunes and trains the four models (grid search for BiLSTM, Optuna for PubMedBERT); selection on validation macro-F1 | `data/model/`, `outputs/figures/`, `outputs/reports/` |
| 4b | `4b_TestEval` | Evaluates the four saved models on the test set | `outputs/test_{MODE}/` |

Notes:
- **You don't have to start at 0.** Every notebook's output is in the repo. To check the reported results, extract the data, put the models in `data/model/` and run **4b**.
- **Notebook 1** calls the Gemini API, and its output is not deterministic. Re-running it gives different answers, so the generated data we used is included.
- **4a** skips any model that already has a folder in `data/model/`. Set `RETRAIN = True` to train again.
- **4b**: set `MODE` to `"full"` (normal + mixed answers), `"regular"` (normal only) or `"mixed"` (mixed only).
- **`4a_TrainTune_Colab`** is the same as 4a for Google Colab. Put a copy of `data/` in a Google Drive folder and set `PROJECT_DIR` in its first cell to that folder.

## Random seeds

All seeds are fixed in the notebooks and can be changed there.

| Notebook | Setting | Value | Controls |
|----------|---------|-------|----------|
| 0  | `SEED` | 42 | train/val split (`StratifiedGroupKFold`) |
| 1  | `PLAN_SEED` | 42 | pair selection, generation plans, normal/mixed test split, filtering, review sample |
| 2b | `SEED` | 21 | annotation sheet sampling and order, bootstrap of the kappa intervals |
| 3  | `RANDOM_SEED` | 42 | random vectors for words missing from BioWordVec |
| 4a | `SEED` | 592 | `random`, NumPy, PyTorch (CPU + CUDA) and the Optuna TPE sampler |

Retraining on a GPU can still give slightly different numbers, because some CUDA operations are not deterministic. The saved models and `outputs/` hold the results reported in the thesis.
