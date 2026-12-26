"""
Project UAS Individu Pembelajaran Mesin
Judul   : Klasifikasi Risiko Gagal Jantung Menggunakan Logistic Regression
Nama    : I Made Indra Udayana
NIM     : 2413231025
Kelas   : Informatika - UHN I Gusti Bagus Sugriwa Denpasar
"""

import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve, classification_report
)


def load_or_generate_dataset(config: dict) -> pd.DataFrame:
    """Memuat dataset UTS atau merekonstruksi simulasi yang identik (seed=42)."""
    try:
        df = pd.read_csv(config["data_path"])
        print(f"Dataset dimuat dari {config['data_path']} | shape={df.shape}")
    except FileNotFoundError:
        np.random.seed(config["random_seed"])
        data = {
            "Umur": np.random.randint(40, 90, 200),
            "Tekanan_Darah": np.random.randint(90, 180, 200),
            "Kolesterol": np.random.randint(150, 320, 200),
            "Gula_Darah": np.random.choice(["Normal", "Tinggi", np.nan], 200),
            "Merokok": np.random.choice(["Ya", "Tidak"], 200),
            "Gagal_Jantung": np.random.choice([0, 1], 200),
        }
        df = pd.DataFrame(data)
        df = pd.concat([df, df.iloc[[0, 1, 2]]], ignore_index=True)
        print(f"Dataset simulasi UTS dibuat | shape={df.shape}")
    return df


def main():
    with open("config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    seed = cfg["random_seed"]
    df_raw = load_or_generate_dataset(cfg)

    # Perbaikan 1: Normalisasi string 'nan' menjadi np.nan asli
    df = df_raw.copy()
    df["Gula_Darah"] = df["Gula_Darah"].replace("nan", np.nan)
    print("Missing Gula_Darah setelah perbaikan string 'nan':", int(df["Gula_Darah"].isna().sum()))

    # Perbaikan 2: Hapus duplikat sebelum split
    dup_before = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Duplikat dihapus: {dup_before} | shape bersih: {df.shape}")

    X = df.drop(columns=[cfg["target"]])
    y = df[cfg["target"]]

    # Perbaikan 3: Stratified train-test split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg["test_size"], random_state=seed, stratify=y
    )
    print(f"Train: {X_train.shape[0]} baris | Test: {X_test.shape[0]} baris")

    # Perbaikan 4: Pipeline preprocessing (fit HANYA pada train -> bebas data leakage)
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(drop="if_binary", handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("num", num_pipe, cfg["numeric_features"]),
        ("cat", cat_pipe, cfg["categorical_features"]),
    ])

    pipe = Pipeline([
        ("preprocess", preprocessor),
        ("clf", LogisticRegression(penalty="l2", solver="lbfgs", max_iter=1000, random_state=seed)),
    ])

    # Penyetelan hyperparameter dengan Stratified 5-Fold CV pada data train saja
    cv = StratifiedKFold(n_splits=cfg["cv_folds"], shuffle=True, random_state=seed)
    grid = GridSearchCV(
        pipe,
        param_grid={"clf__C": cfg["c_grid"]},
        cv=cv,
        scoring=cfg["primary_metric"],
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_
    print(f"\nBest Params: {grid.best_params_} | Best CV F1: {grid.best_score_:.4f}")

    # Evaluasi pada data test
    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    print("\n=== HASIL EVALUASI DATA UJI (TEST SET) ===")
    print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"Recall   : {recall_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"F1-Score : {f1_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"ROC-AUC  : {roc_auc_score(y_test, y_prob):.4f}")
    print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred, digits=4))

    # Perbandingan dengan Baseline Dummy (kelas mayoritas)
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)
    y_base = dummy.predict(X_test)
    print(f"Baseline Accuracy: {accuracy_score(y_test, y_base):.4f} | F1: {f1_score(y_test, y_base, zero_division=0):.4f}")

    # Simpan pipeline lengkap (preprocessing + model)
    joblib.dump(best_model, cfg["model_path"])
    print(f"\nPipeline model tersimpan di: {cfg['model_path']}")


if __name__ == "__main__":
    main()
