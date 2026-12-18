# FedJEPA-PL on real hospitals: eICU experiment plan

Status: draft, 17 Dec 2026. The decisions taken so far are marked **[decided]**; open ones are marked **[ask]**.

## 1. Goal

This is a new, stand-alone paper **[decided]**. It tests federated label transfer on real hospitals instead of hospitals simulated from one database. Possible targets are IEEE JBHI or npj Digital Medicine. The JBI submission (simulated MIMIC-III hospitals) stays under review. If JBI asks for real-data validation, a subset of these results can answer it.

The paper tests four claims, set before any eICU result is seen:

| ID | Claim | Test |
|---|---|---|
| H1 | At scarce budgets (≤ 6% labelled), FedJEPA-PL beats every privacy-preserving comparator on real hospitals | Paired bootstrap, pooled and per-hospital AUPRC |
| H2 | Federation-wide thresholds give usable positives to hospitals with zero confirmed cases | AUPRC at zero-label hospitals, with vs without transferred labels |
| H3 | The cross-representation student beats self-training | Student vs self-trained probe on the same pseudo-labels |
| H4 | The method transfers to an unseen health system | Zero-shot evaluation on MIMIC-IV, plus MIMIC-IV joining with 0 labels |

Under real feature shift, the aggregator comparison (FedAvg vs FedProx vs FedLN) becomes a real question again. It is reported as secondary.

## 2. Data

### 2.1 eICU-CRD v2.0 (federation) [decided: access approved]
- Released by Philips and the MIT Laboratory for Computational Physiology. About 200k ICU unit stays of about 139k patients from 208 US hospitals, admitted 2014–2015.
- Each stay has a real `hospitalid`. Hospital attributes include region, teaching status and bed-size band.
- Known issue: microbiology (`microLab`) and medication records are incomplete in many hospitals, so Sepsis-3 cannot be defined everywhere. Hospital eligibility is therefore part of the protocol (§2.3).

### 2.2 MIMIC-IV (unseen external site) [decided]
- A different health system (Beth Israel Deaconess, 2008–2019). It is never used for training or for any design choice.
- **[ask]** MIMIC-IV needs its own PhysioNet data use agreement, separate from MIMIC-III. Please confirm you have signed it, or request it now. It is not needed until milestone M5.

### 2.3 Cohort and labels [decided: established cohort]
- The cohort is built with the R package **ricu**. ricu harmonises concepts across eICU and MIMIC-IV and implements Sepsis-3: suspected infection from antibiotics plus cultures, and a SOFA rise of at least 2. This follows the YAIB sepsis task and Moor et al. (2023).
- Using the same code for both databases means the external MIMIC-IV site uses an identical feature and label definition.
- Inclusion criteria (to be confirmed in code against the YAIB cohort scripts): adults; ICU stay of at least 6 h; enough measurements; sepsis onset not in the first hours of the stay.
- Hospital eligibility, following Moor et al. 2023: the hospital records cultures and antibiotics for a minimum share of its stays; it has at least 200 eligible stays; and it has at least 10 septic stays. The exact thresholds go into the frozen config (§5) before any model is trained.
- Features: the harmonised ricu/YAIB vitals and labs (about 50 dynamic variables, plus age, sex, height and weight). Same hourly descriptors and 32-hour window as the JBI paper.
- **[decided at M2, 2026-12-18]** Cohort results and choices (aggregates from the full eICU-CRD 2.0 cohort kernel):
  - 200,859 stays / 139,367 patients / 208 hospitals; 183,910 adult stays with LOS >= 6 h.
  - Strict Sepsis-3 (antibiotics AND cultures) is unusable: 90% of hospitals record no cultures, leaving 48 non-early cases. **Main label = antibiotics-only Sepsis-3** (SOFA rise >= 2 plus antibiotics); strict Sepsis-3 is reported only as a sensitivity check where cultures are recorded. The missing cultures are a stated limitation.
  - Antibiotics-only: 37,925 septic, of whom 25,377 have onset in the first 4 ICU hours and are excluded -> 158,533 stays, 12,548 septic (7.9%).
  - **Eligibility = >= 500 stays and >= 10 septic stays** -> 67 hospitals, 98,727 stays, 11,063 septic. Hospitals without antibiotic records drop out automatically.
  - **Framing = same as the MIMIC/JBI paper** (stay-level prediction at the onset hour, controls at a matched time), so eICU is a direct replication.
  - All 48 YAIB features load. Coverage is low for temp (10%), sbp/dbp (25%) and several rare labs; check the temperature and noninvasive blood pressure mapping before freezing the config.

## 3. Federation design

- **Clients are real hospitals.** Federation size K ∈ {5, 10, 20} **[decided]**. For each K, three federations are drawn at random from the eligible hospitals, stratified by size, so results don't hinge on one hospital mix.
- **Test data:** within every hospital, 5-fold cross-validation grouped by patient (`uniquepid`). Every hospital keeps its own held-out patients.
- **Label budgets:** each hospital reviews a random fraction f ∈ {1, 3, 6, 12, 25, 100}% of its stays, with 3 draws per fold. The 1% budget is new: on real hospitals with a few hundred stays it produces many zero-label hospitals.
- **Optional:** zero-label newcomer hospitals inside eICU. You didn't pick this, but it costs almost nothing extra, because hospitals with 0 confirmed cases already occur at low budgets. I will report them as a subgroup analysis (H2) unless you object.

## 4. Methods compared

The comparator set is the JBI one, trimmed to what earned its place:

| Group | Conditions |
|---|---|
| Proposed | FedJEPA-PL; FedJEPA-PL-XGB (local XGBoost + transferred pseudo-labels) |
| Ablations | FedJEPA probe; FedJEPA self-training; Raw-PL |
| Other SSL, same federation | Fed-MAE-PL, Fed-CL-PL |
| Supervised | Fed-LR, Fed-TCN, Local-XGB, Local-LR |
| Non-private references | Pooled-XGB, Pooled-JEPA-PL |
| Aggregators (K = 10, secondary) | FedAvg, FedProx, FedLN, all at E = 3 |

Dropped: anomaly detectors, label spreading and the fine-tuning variants. They were clearly inferior in the JBI study and cost GPU time.

## 5. Pre-registration (the fix for the JBI limitation)

1. Before the first eICU training run, every hyperparameter is written to `eicu/frozen_config.json` and committed to git. Its SHA is recorded in the paper. This covers: encoder and JEPA settings; E = 3, R = 40; ρ = 0.5 and w = 0.5; the probe and student; and the eligibility thresholds.
2. Nothing in that file changes after main results are seen. Any later analysis is labelled exploratory.
3. MIMIC-IV is evaluated **once**, at the end, with the frozen pipeline.

## 6. Compute on Kaggle

You are signed in to the Kaggle CLI (account `umairbmansoor`). This project gets most of your weekly GPU quota **[decided]**.

| Kernel (all private) | Type | Does | Output |
|---|---|---|---|
| `fedjepa-eicu-cohort` | R, CPU, internet on | Downloads eICU from PhysioNet with ricu (credentials as Kaggle Secrets), imports it, builds the cohort, labels and hospital table | Private dataset: hourly tensors (npz), labels, hospital ids; **plus an aggregate-only report** |
| `fedjepa-eicu-pretrain` | Python, GPU (2×T4) | Federated JEPA / MAE / contrastive pretraining for each (K, draw, fold) | Encoder checkpoints (private) |
| `fedjepa-eicu-downstream` | Python, GPU or CPU | Probes, pseudo-labelling, students, comparators, bootstrap | Aggregate metrics JSON only |
| `fedjepa-miiv-cohort` | R, CPU | Same ricu pipeline for MIMIC-IV | Private dataset |
| `fedjepa-miiv-eval` | Python | One frozen external evaluation | Aggregate metrics JSON only |

**Estimated GPU time.** The JBI runs took about 26 CPU-minutes each on 3,200 stays. A K = 10 federation has roughly 10–20k stays; on a T4 I expect about 3–6 minutes per pretraining run. The main grid (3 K × 3 draws × 5 folds × {JEPA, MAE, CL, pooled JEPA}) is about 180 runs, or 10–18 GPU hours. Add about 4 hours for the aggregator study. That is roughly 1–1.5 weeks of quota, with sessions checkpointed to survive the 12-hour limit.

## 7. Data-protection rules (PhysioNet agreement)

- PhysioNet credentials are stored only as **Kaggle Secrets** (`PHYSIONET_USER`, `PHYSIONET_PASS`). You enter them in Kaggle's UI; I never see them.
- All Kaggle datasets and kernels stay **private**. Nothing derived from eICU or MIMIC-IV is published or committed to git.
- **I see aggregates only.** Kernels print counts, prevalences and metrics; they never print rows, per-stay predictions or per-patient values. PhysioNet's guidance forbids sending credentialed data to online AI services, and this rule keeps us compliant.
- The open **eICU demo** (about 2,500 stays, no credentialing) is used for the first end-to-end dry run.

## 8. Milestones

| # | Milestone | Needs from you | Decision point |
|---|---|---|---|
| M0 | Add `PHYSIONET_USER` / `PHYSIONET_PASS` as Kaggle Secrets | 5 minutes in the Kaggle UI | — |
| M1 | Dry run of the whole pipeline on the eICU demo (CPU) | — | — |
| M2 | Full eICU cohort with an aggregate report: eligible hospitals, stays, prevalence by hospital | — | Task framing (§2.3); eligibility thresholds |
| M3 | Freeze and commit `frozen_config.json` — **done 2026-12-18, commit 05b9490 (branch eicu-preregistration)** | Approve the config | Go / no-go for the main grid |
| M4 | Main grid (K ∈ {5, 10, 20}) and the aggregator study on GPU | Kaggle quota | — |
| M5 | MIMIC-IV cohort and one frozen external evaluation | MIMIC-IV access | — |
| M6 | Analysis, figures, first paper draft | — | Target journal |

## 9. Risks

- **Too few eligible hospitals** (cultures missing): relax the eligibility thresholds or use K ≤ 10 only. This is decided at M2, before any training.
- **ricu import on Kaggle** (disk and RAM for `vitalPeriodic`): import only the needed tables; fall back to DuckDB over the csv.gz files.
- **Kaggle API flakiness** (seen in your SenseMed project): watch loops match only the final kernel status, and long runs checkpoint to the output folder.
