"""
generate_dataset.py
--------------------
Creates a synthetic Chronic Kidney Disease (CKD) clinical dataset for the
"Early Detection of Chronic Kidney Disease" project.

The feature set mirrors the well-known UCI CKD dataset (24 clinical
attributes + class label), but every value here is randomly generated
(no real patient data is used). CKD-positive records are sampled with
biomarker distributions shifted the way real CKD labs typically shift
(higher blood urea/creatinine, lower hemoglobin, etc.) so the resulting
dataset is learnable but still clearly synthetic.

Run:
    python generate_dataset.py

Output:
    data/ckd_dataset.csv
"""

import numpy as np
import pandas as pd

RANDOM_SEED = 42
N_SAMPLES = 1000
CKD_RATIO = 0.4  # ~40% positive class, roughly matching real-world screening rates

rng = np.random.default_rng(RANDOM_SEED)


def make_class(n, ckd: bool) -> pd.DataFrame:
    """Generate n synthetic patient records for one class (ckd / not ckd)."""

    if ckd:
        age = rng.normal(55, 16, n).clip(2, 95)
        bp = rng.normal(80, 16, n).clip(50, 180)          # blood pressure (mm/Hg)
        sg = rng.choice([1.005, 1.010, 1.015, 1.020, 1.025], n, p=[0.25, 0.3, 0.25, 0.13, 0.07])
        al = rng.choice([0, 1, 2, 3, 4, 5], n, p=[0.15, 0.2, 0.22, 0.2, 0.15, 0.08])
        su = rng.choice([0, 1, 2, 3, 4, 5], n, p=[0.5, 0.15, 0.13, 0.12, 0.07, 0.03])
        rbc = rng.choice(["normal", "abnormal"], n, p=[0.55, 0.45])
        pc = rng.choice(["normal", "abnormal"], n, p=[0.5, 0.5])
        pcc = rng.choice(["notpresent", "present"], n, p=[0.7, 0.3])
        ba = rng.choice(["notpresent", "present"], n, p=[0.82, 0.18])
        bgr = rng.normal(145, 60, n).clip(70, 490)
        bu = rng.normal(75, 45, n).clip(10, 390)
        sc = rng.normal(2.8, 2.6, n).clip(0.4, 76)
        sod = rng.normal(135, 8, n).clip(110, 150)
        pot = rng.normal(4.6, 1.1, n).clip(2.5, 47)
        hemo = rng.normal(11.3, 2.4, n).clip(3.1, 17.8)
        pcv = rng.normal(35, 8, n).clip(9, 54)
        wbcc = rng.normal(8700, 2700, n).clip(2200, 26400)
        rbcc = rng.normal(4.2, 1.0, n).clip(2.1, 8.0)
        htn = rng.choice(["yes", "no"], n, p=[0.55, 0.45])
        dm = rng.choice(["yes", "no"], n, p=[0.45, 0.55])
        cad = rng.choice(["yes", "no"], n, p=[0.2, 0.8])
        appet = rng.choice(["good", "poor"], n, p=[0.55, 0.45])
        pe = rng.choice(["yes", "no"], n, p=[0.35, 0.65])
        ane = rng.choice(["yes", "no"], n, p=[0.4, 0.6])
    else:
        age = rng.normal(45, 17, n).clip(2, 90)
        bp = rng.normal(76, 12, n).clip(50, 140)
        sg = rng.choice([1.010, 1.015, 1.020, 1.025], n, p=[0.1, 0.25, 0.35, 0.3])
        al = rng.choice([0, 1, 2], n, p=[0.75, 0.16, 0.09])
        su = rng.choice([0, 1, 2], n, p=[0.82, 0.12, 0.06])
        rbc = rng.choice(["normal", "abnormal"], n, p=[0.88, 0.12])
        pc = rng.choice(["normal", "abnormal"], n, p=[0.88, 0.12])
        pcc = rng.choice(["notpresent", "present"], n, p=[0.92, 0.08])
        ba = rng.choice(["notpresent", "present"], n, p=[0.95, 0.05])
        bgr = rng.normal(112, 25, n).clip(70, 250)
        bu = rng.normal(38, 16, n).clip(10, 100)
        sc = rng.normal(1.1, 0.5, n).clip(0.4, 3.5)
        sod = rng.normal(139, 4, n).clip(125, 148)
        pot = rng.normal(4.3, 0.5, n).clip(3.0, 6.2)
        hemo = rng.normal(13.9, 1.8, n).clip(9.0, 18.0)
        pcv = rng.normal(42, 5.5, n).clip(28, 54)
        wbcc = rng.normal(7900, 1900, n).clip(3500, 14000)
        rbcc = rng.normal(4.9, 0.6, n).clip(3.2, 6.5)
        htn = rng.choice(["yes", "no"], n, p=[0.15, 0.85])
        dm = rng.choice(["yes", "no"], n, p=[0.15, 0.85])
        cad = rng.choice(["yes", "no"], n, p=[0.07, 0.93])
        appet = rng.choice(["good", "poor"], n, p=[0.88, 0.12])
        pe = rng.choice(["yes", "no"], n, p=[0.08, 0.92])
        ane = rng.choice(["yes", "no"], n, p=[0.1, 0.9])

    return pd.DataFrame({
        "age": age.round(0),
        "bp": bp.round(0),
        "sg": sg,
        "al": al,
        "su": su,
        "rbc": rbc,
        "pc": pc,
        "pcc": pcc,
        "ba": ba,
        "bgr": bgr.round(0),
        "bu": bu.round(1),
        "sc": sc.round(2),
        "sod": sod.round(1),
        "pot": pot.round(2),
        "hemo": hemo.round(1),
        "pcv": pcv.round(0),
        "wbcc": wbcc.round(0),
        "rbcc": rbcc.round(2),
        "htn": htn,
        "dm": dm,
        "cad": cad,
        "appet": appet,
        "pe": pe,
        "ane": ane,
        "classification": "ckd" if ckd else "notckd",
    })


def inject_label_noise(df: pd.DataFrame, frac: float = 0.04) -> pd.DataFrame:
    """Flip a small fraction of class labels to simulate early-stage / borderline
    diagnostic cases where lab values don't cleanly match the outcome yet."""
    df = df.copy()
    n_flip = int(len(df) * frac)
    idx = rng.choice(df.index, size=n_flip, replace=False)
    df.loc[idx, "classification"] = df.loc[idx, "classification"].map(
        {"ckd": "notckd", "notckd": "ckd"}
    )
    return df


def inject_missing(df: pd.DataFrame, frac: float = 0.03) -> pd.DataFrame:
    """Randomly blank out a small fraction of cells to mimic real clinical data."""
    df = df.copy()
    n_cells = int(df.shape[0] * (df.shape[1] - 1) * frac)  # never blank the label
    cols = df.columns.drop("classification")
    for _ in range(n_cells):
        r = rng.integers(0, df.shape[0])
        c = rng.choice(cols)
        df.at[r, c] = np.nan
    return df


def main():
    n_ckd = int(N_SAMPLES * CKD_RATIO)
    n_healthy = N_SAMPLES - n_ckd

    ckd_df = make_class(n_ckd, ckd=True)
    healthy_df = make_class(n_healthy, ckd=False)

    df = pd.concat([ckd_df, healthy_df], ignore_index=True)
    df = df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    df = inject_label_noise(df)
    df.insert(0, "id", range(1, len(df) + 1))
    df = inject_missing(df)

    out_path = "data/ckd_dataset.csv"
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} rows x {df.shape[1]} columns to {out_path}")
    print(df["classification"].value_counts())


if __name__ == "__main__":
    main()
