# SatelliteShield: Explainable and Resource-Aware CubeSat Intrusion Detection

An experimental framework for intrusion detection on simulated CubeSat telemetry. SatelliteShield compares **Random Forest**, **XGBoost**, and **Logistic Regression** across five scenario classes from the public **CuCD-ID v3** dataset (NOS3 / Core Flight System). Beyond clean-test performance, it evaluates robustness under distribution shift, model size, inference latency, and the stability of SHAP explanations.

> **Scope:** CuCD-ID is generated using a software-in-the-loop NOS3 / cFS simulation. This work is a simulation-based case study; it does **not** establish performance on real spacecraft telemetry or flight hardware.

**Full research write-up and figures:** [SatelliteShield project page](https://sarahbrahmi06.github.io/portfolio/satelliteshield.html)

---

## Research questions

1. **RQ1 — Clean performance:** How do Random Forest, XGBoost, and Logistic Regression compare on a held-out clean telemetry split?
2. **RQ2 — Distribution shift:** How much performance do the models retain on the supplied noise-augmented file, without retraining?
3. **RQ3 — Model trade-offs:** What trade-offs appear between predictive performance, interpretability, model footprint, and inference latency?

## Key findings

| Model | Clean macro-F1 | Shifted macro-F1 | Drop | Model size | Original latency | Re-measured single-thread latency |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 1.000 | 0.644 | 0.357 | 734 KB | 70.7 ms (multi-threaded) | 7.27 ms |
| XGBoost | 1.000 | 0.635 | 0.365 | 769 KB | 5.79 ms | Not re-measured |
| Logistic Regression | 1.000 | 0.238 | 0.762 | 3.2 KB | 2.70 ms | 1.07 ms |

- **Clean performance does not separate the models.** All three classify all 4,750 held-out records correctly.
- **Distribution shift does.** On the shifted file, macro-F1 falls to 0.644 for Random Forest, 0.635 for XGBoost, and 0.238 for Logistic Regression.
- **The tree-model ranking is not conclusive.** A same-configuration, same-seed Random Forest retraining scored 0.526 on the shifted file.
- **Scaling alone does not explain Logistic Regression's collapse.** Robust scaling did not improve the result (0.210). Removing seven strongly shifted features raised macro-F1 to 0.784, but those features were selected after inspecting the shifted file. This is a diagnostic result, not a valid model-selection result.
- **Stable explanations do not guarantee reliable predictions.** Random Forest SHAP top-10 rankings shared 9 of 10 features for four classes and 10 of 10 for one class between clean and shifted samples, even as macro-F1 fell.

> **Latency caveat:** The two latency columns were measured on different machines and must not be compared directly. None of the measurements were obtained on flight-like hardware.

## Figures

The repository's `results/figures/` directory contains the experiment plots, including:

- Clean-versus-shifted performance and model-size trade-off.
- Confusion matrices for Random Forest, XGBoost, and Logistic Regression.
- Random Forest SHAP feature-importance plots.
- Per-class SHAP summaries.

See the [full project page](https://sarahbrahmi06.github.io/portfolio/satelliteshield.html) for the visual results and discussion.

## Dataset

**CuCD-ID version 3** — CubeSat cybersecurity dataset for intrusion detection, distributed under **CC BY 4.0**.

| File | Records | Columns | Class distribution |
|---|---:|---:|---|
| Clean dataset | 25,000 | 31 | 5,000 per class |
| Noise-augmented dataset | 22,465 | 23 | 3,622 / 4,307 / 4,709 / 4,878 / 4,949 for classes 0–4 |

The five documented scenarios are:

1. Normal operation
2. Command flooding
3. GPS data injection
4. Defence impairment
5. Storage exhaustion

This repository reports results using the numeric class labels (0–4).

The dataset is **not included** in this repository. Download it from [Mendeley Data — CuCD-ID v3](https://data.mendeley.com/datasets/7n2d42pm3n/3).

After downloading, place the files in the following locations:

```text
data/
├── raw_dataset.csv
└── noised_dataset.csv
```

The noise-augmented file is derived from the clean file. It is used only as a **distribution-shift stress test**, not as an independent test set.

## Methodology

### Preprocessing and leakage audit

- Retain numeric columns and remove constant columns.
- Replace infinite values with missing values.
- Split the data before imputation; calculate missing-value medians on training records only and reuse them for held-out and shifted data.
- Exclude identifier-like and protocol-fingerprint columns: `MsgId`, `ApId`, `CmdCode`, `TimeRadians`, and `SequenceCount`.
- `MsgId` and `ApId` encode the same information: `MsgId = ApId + 6144`.
- Retain 18 behavioural features, as specified in `config.json`: message length, sliding-window statistics (count, unique IDs, average and standard deviation of length, interval mean / max / min), and operating-system memory counters.

A single-feature shallow-tree audit showed that some window-timing features alone reached approximately **0.98–0.99 macro-F1**, indicating that the simulated scenarios are highly separable.

### Blocked temporal split

The dataset is ordered by scenario, and neighbouring records share overlapping sliding windows. A random split could therefore place near-duplicate windows in both training and test sets.

Within each class block:

- The first 80% is used for training.
- A 50-record gap is discarded.
- The final 950 records are held out for testing.

This produces **20,000 training records** and **4,750 test records**.

> The split is **leakage-aware, not leakage-free**. The gap has not been verified against the longest feature-window horizon, and training and test records come from the same simulated run.

### Models

| Model | Configuration |
|---|---|
| Random Forest | 150 trees, maximum depth 15, balanced class weights, seed 42 |
| XGBoost | 200 trees, maximum depth 6, learning rate 0.1, seed 42 |
| Logistic Regression | Standardised inputs, balanced class weights, 1,000 iterations, seed 42 |

### Evaluation

- **Detection:** Macro-F1, precision, recall, and per-class reports on the clean test split.
- **Robustness:** Clean-trained models applied to the shifted file without retraining, using the same 18 features.
- **Efficiency:** Serialised model size and batch-size-1 latency over 200 test records (best of five repeats).
- **Explainability:** SHAP `TreeExplainer` for Random Forest, using 300 samples and mean absolute SHAP values per class, compared between clean and shifted samples.

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── data/                    # Place raw_dataset.csv and noised_dataset.csv here (not tracked)
├── src/
│   ├── preprocessing.py     # Feature selection, cleaning, blocked split
│   ├── train.py             # Trains RF, XGBoost, and LR; saves models
│   ├── evaluate.py          # Clean metrics, shift test, size, and latency
│   └── explain.py           # SHAP analysis on clean and shifted samples
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_model_training.ipynb
│   └── 03_explainability.ipynb
├── results/
│   ├── metrics/             # Detection, efficiency, robustness, and SHAP CSVs
│   ├── figures/             # Confusion matrices, trade-off plot, SHAP plots
│   └── models/              # Serialised models (.joblib)
└── paper/
    └── SatelliteShield_Research_Paper.pdf
```

## Reproducing the experiments

### 1. Clone the repository

```bash
git clone https://github.com/sarahbrahmi06/satellite-cybersecurity-ids.git
cd satellite-cybersecurity-ids
```

### 2. Create an environment and install dependencies

```bash
python -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows
venv\\Scripts\\activate

pip install -r requirements.txt
```

### 3. Add the dataset

Download CuCD-ID v3 and place `raw_dataset.csv` and `noised_dataset.csv` in the `data/` directory, following the structure above.

### 4. Run the pipeline

```bash
python -m src.train --split blocked
python -m src.evaluate --split blocked
python -m src.explain --split blocked
```

Outputs are written to `results/`.

> **Reproducibility note:** `requirements.txt` currently lists dependencies without pinning exact versions. Record the installed package versions (for example, with `pip freeze`) after a successful run. Serialised scikit-learn models may fail to load under a different scikit-learn version.
>
> **Historical-results note:** The tracked CSV metrics were generated before the train-only imputation correction. Rerunning the updated pipeline may change results. Treat the committed metrics as archived outputs until the corrected pipeline has been rerun and the paper and project page have been reconciled.

## Limitations

- **Simulation only:** No real satellite traffic or flight hardware was used.
- **Within-run evaluation:** Training and test windows come from the same simulated run. Generalisation to another run, mission, or spacecraft configuration remains untested.
- **Perfect clean scores:** A macro-F1 of 1.000 indicates that the scenarios are easy to separate in this dataset; it does not mean the intrusion-detection problem is solved.
- **Derived stress-test file:** The noise-augmented data comes from the clean data, has a different size and class balance, and represents only one severe shift.
- **Run-to-run variability:** Random Forest shifted from 0.644 to 0.526 on retraining. The experiments use few runs and report no confidence intervals.
- **Post-hoc diagnostic subset:** The 11-feature Logistic Regression result used information from the shifted file.
- **Efficiency measurements:** Measurements were made on general-purpose computers and in different environments for the two latency columns. XGBoost was not re-measured under single-thread conditions.
- **Explanation limits:** SHAP indicates which features a model uses; it does not establish which features cause an attack to succeed.

## Next steps

1. Repeat experiments across multiple random seeds and report confidence intervals.
2. Validate on a separate simulation run or an independent spacecraft dataset.
3. Verify the temporal gap against the maximum feature-window horizon.
4. Run feature-group ablations using a selection procedure that does not inspect the stress-test file.
5. Re-measure all models under identical hardware, threading, and batch-size conditions.
6. Pair SHAP explanations with explicit input-drift and predictive-health monitoring.

## References

1. *CANSat-IDS: An adaptive distributed intrusion detection system for satellites.* **Computers & Security**, 2024. [https://doi.org/10.1016/j.cose.2024.104033](https://doi.org/10.1016/j.cose.2024.104033)
2. *SpIDER: Space satellite intrusion detection using explainable reinforcement learning for next-generation satellite communication networks*, 2026. [MDPI](https://www.mdpi.com/2673-4001/7/1/3)
3. *CuCD-ID: CubeSat cybersecurity dataset for intrusion detection.* Mendeley Data, version 3, CC BY 4.0. [Dataset](https://data.mendeley.com/datasets/7n2d42pm3n/3)
4. *Simulating and observing satellite threats: A monitoring-aware cyber range for satellite security training (OpenSatRange).* ESA Security for Space Systems, 2025. [Paper](https://security4space.esa.int/2025/papers/21)
5. S. M. Lundberg and S.-I. Lee. “A unified approach to interpreting model predictions.” **NeurIPS**, 2017.
6. D. Arp et al. “Dos and don'ts of machine learning in computer security.” **USENIX Security Symposium**, 2022.

## Author

**Brahmi Sarah Kaouther**  
Final-year Cybersecurity Engineering student, École Supérieure en Informatique, Sidi Bel Abbès (ESI-SBA).

- **Portfolio:** [sarahbrahmi06.github.io/portfolio](https://sarahbrahmi06.github.io/portfolio/)
- **Project page:** [SatelliteShield](https://sarahbrahmi06.github.io/portfolio/satelliteshield.html)
- **Repository:** [satellite-cybersecurity-ids](https://github.com/sarahbrahmi06/satellite-cybersecurity-ids)

## License

Add a license for the code (for example, the MIT License) before distributing the repository. The CuCD-ID dataset is distributed separately under **CC BY 4.0**.
