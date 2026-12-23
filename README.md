# Early Detection of Chronic Kidney Disease (IBM Project)

A machine learning mini-project that predicts whether a patient is likely to have
Chronic Kidney Disease (CKD) from routine clinical measurements, aimed at flagging
at-risk patients early for further testing.

## Project structure

```
IBM/
├── CKD_Early_Detection.ipynb   # Main notebook: EDA, preprocessing, training, evaluation
├── generate_dataset.py         # Script that generated the synthetic dataset
├── data/
│   └── ckd_dataset.csv         # 1000-row synthetic clinical dataset (24 features + label)
├── model/
│   ├── ckd_model.pkl           # Best trained model (saved with joblib)
│   ├── scaler.pkl              # StandardScaler fitted on training data
│   └── feature_columns.pkl     # Column order expected by the model
├── requirements.txt
└── README.md
```

## Dataset

`data/ckd_dataset.csv` is **synthetically generated** (see `generate_dataset.py`) — no real
patient data is used. It mirrors the structure of the well-known UCI "Chronic Kidney Disease"
dataset: 24 clinical attributes (age, blood pressure, specific gravity, albumin, sugar, red
blood cells, pus cells, blood glucose, blood urea, serum creatinine, sodium, potassium,
hemoglobin, packed cell volume, white/red blood cell counts, hypertension, diabetes, coronary
artery disease, appetite, pedal edema, anemia) plus a `classification` label (`ckd` / `notckd`).

A small amount of missing data and label noise (borderline/early-stage cases) is injected on
purpose so the notebook demonstrates realistic cleaning and doesn't produce a trivial 100%
accuracy result.

To regenerate the dataset (or change the sample size / class ratio), edit the constants at the
top of `generate_dataset.py` and re-run:

```bash
python generate_dataset.py
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook CKD_Early_Detection.ipynb
```

Run all cells top to bottom. The notebook will:

1. Load and explore the dataset (class balance, missing values, feature distributions,
   correlation heatmap)
2. Clean and preprocess the data (imputation, encoding, scaling)
3. Split into train/test sets
4. Train three models — Logistic Regression, Random Forest, and SVM (RBF kernel)
5. Compare them on accuracy, precision, recall, F1, and ROC-AUC
6. Plot a confusion matrix and ROC curves for the best model
7. Show feature importance (which lab values matter most for CKD prediction)
8. Save the best model to `model/ckd_model.pkl`
9. Run a live prediction on one example patient using `predict_ckd()`

## Results (on the bundled synthetic dataset)

| Model               | Accuracy | Precision | Recall | F1   | ROC-AUC |
|---------------------|----------|-----------|--------|------|---------|
| Random Forest        | ~0.94    | ~0.93     | ~0.93  | ~0.93| ~0.94   |
| Logistic Regression   | ~0.93    | ~0.93     | ~0.90  | ~0.91| ~0.94   |
| SVM (RBF)             | ~0.93    | ~0.93     | ~0.90  | ~0.91| ~0.95   |

The most predictive features are typically hemoglobin, serum creatinine, blood urea, albumin,
and packed cell volume — consistent with real clinical markers of kidney function.

## Disclaimer

This is an **educational demonstration**, not a diagnostic tool. It is trained on synthetic
data. A real deployment would require an ethically sourced, IRB-approved clinical dataset,
external validation, and review by qualified clinicians before any clinical use.
