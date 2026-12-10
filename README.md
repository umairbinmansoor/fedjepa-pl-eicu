# FedJEPA-PL: federated self-supervised pseudo-labelling for early sepsis prediction

Code for *Federated self-supervised pseudo-labelling for early sepsis prediction across hospitals with scarce confirmed cases* (Mansoor, Rashid and Naqvi; manuscript under review at *Computers in Biology and Medicine*).

Hospitals pretrain a joint-embedding predictive architecture (JEPA) by federated averaging on all of their unlabelled ICU stays. A federated probe then pseudo-labels unlabelled stays whose predictions stay consistent when variables are hidden, with federation-wide thresholds set from histograms alone. A federated logistic-regression student on raw descriptors learns from the labelled and pseudo-labelled stays. Federated learning is simulated in one process in plain PyTorch.

## Data

The experiments use the Sepsis-3 cohort released by Moor et al. (2019), derived from MIMIC-III. **No data are included in this repository.** MIMIC-III requires credentialed access through PhysioNet (https://physionet.org/content/mimiciii/), and its data use agreement does not allow derived data to be redistributed.

The code expects the Split_1 files of that release:

```
train_csv_hor_0_split_1.csv   valid_csv_hor_0_split_1.csv
train_csv_hor_6_split_1.csv   valid_csv_hor_6_split_1.csv
```

Put them in `data/Split_1/` next to `experiments/`, or set `SEPSIS_DATA_DIR` to their folder. Outputs go to `experiments/results/` unless `FEDJEPA_RES` is set.

## Setup

```
pip install -r requirements.txt
```

Everything runs on CPU. The reported experiments used 4 cores and no GPU.

## Pipeline

Run from `experiments/`:

| Step | Command | What it does |
|---|---|---|
| 1 | `python pretrain.py` | Label-free pretraining with one local epoch per round: pooled and local JEPA, FedAvg and the alternative aggregators, and the MAE and contrastive baselines, for 3 partitions × 5 folds |
| 2 | `python pretrain.py --plan schedule --pretexts jepa mae contrast --local_epochs 3` | The main schedule: FedAvg pretraining with 40 rounds × 3 local epochs |
| 3 | `python downstream.py` | Label budgets of 3–100% (three draws each), federated probes, pseudo-labelling, students and all comparators; saves held-out predictions |
| 4 | `python analyze.py` | Pooled out-of-fold AUROC/AUPRC with patient-level paired bootstrap; writes `results/summary_h0_{iid,label,case}.json` |
| 5 | `python probe_eval.py --name <run> --enc ...` | Probe-only evaluation, used for the ρ sensitivity analysis (see the script's docstring) |
| 6 | `python make_figures.py` | Figures and LaTeX tables from the summaries |

Use `--procs` to set the number of worker processes. Each script's docstring describes its options.

The three `experiments/results/summary_h0_*.json` files in this repository are the analysis outputs behind the paper's tables and figures. They hold only aggregate metrics, so step 6 can be rerun without the data.

## Code

| File | Contents |
|---|---|
| `data.py` | Cohort loading and the hourly tensor (44 biomarkers × 6 descriptors, 32-hour window) |
| `partition.py` | Simulated hospitals: IID, Dirichlet label skew and case-mix skew, all assigned by patient |
| `common.py` | Folds, hospitals and federated standardisation |
| `fl.py` | Cross-silo federated engine and aggregators (FedAvg, FedProx, FedAdam, FedLN, FedEMA) |
| `models.py` | TCN encoder, JEPA and classifiers |
| `pretext.py` | JEPA, masked-autoencoder and contrastive objectives |
| `pretrain.py`, `downstream.py`, `probe_eval.py`, `analyze.py`, `make_figures.py` | Pipeline stages |
