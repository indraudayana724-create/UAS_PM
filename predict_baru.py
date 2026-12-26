"""Contoh inferensi data pasien baru menggunakan model & preprocessing tersimpan."""
import pickle
import numpy as np
import pandas as pd
from scipy.special import expit

MODEL_PATH = "models/model_gagal_jantung_logreg.pkl"

def predict_patient(pasien_dict):
    with open(MODEL_PATH, "rb") as f:
        art = pickle.load(f)
    pp = art["preprocessor"]
    w = np.array(art["weights"])
    b = art["intercept"]
    df_new = pd.DataFrame([pasien_dict])
    X = pd.DataFrame(index=df_new.index)
    for col in ["Umur", "Tekanan_Darah", "Kolesterol"]:
        X[col] = (df_new[col].fillna(pp["num_means"][col]) - pp["num_means"][col]) / pp["num_stds"][col]
    gula = df_new["Gula_Darah"].replace("nan", np.nan).fillna(pp["gula_mode"])
    merokok = df_new["Merokok"].fillna(pp["merokok_mode"])
    X["Gula_Darah_Tinggi"] = (gula == "Tinggi").astype(float)
    X["Merokok_Ya"] = (merokok == "Ya").astype(float)
    prob = float(expit(X.to_numpy() @ w + b)[0])
    pred = int(prob >= art["threshold"])
    return {"prob_berisiko": round(prob, 4), "prediksi": pred,
            "label": "Berisiko (1)" if pred == 1 else "Tidak Berisiko (0)"}

if __name__ == "__main__":
    sampel = [
        {"Umur": 68, "Tekanan_Darah": 179, "Kolesterol": 178, "Gula_Darah": "Tinggi", "Merokok": "Ya"},
        {"Umur": 88, "Tekanan_Darah": 144, "Kolesterol": 293, "Gula_Darah": "Tinggi", "Merokok": "Tidak"},
        {"Umur": 48, "Tekanan_Darah": 169, "Kolesterol": 273, "Gula_Darah": None, "Merokok": "Ya"},
    ]
    for i, s in enumerate(sampel, 1):
        print(f"Pasien {i}: {s} -> {predict_patient(s)}")
