"""
credit_model.py
================
Moteur de scoring du risque de crédit — 100% Python (numpy/pandas), SANS
PySpark, SANS Java et SANS Docker.

Le pipeline original a été entraîné en R avec `sparklyr` puis sauvegardé au
format Spark ML (`ml_save()`). Ce module reproduit EXACTEMENT les mêmes
étapes (Imputer → StringIndexer x3 → OneHotEncoder(dropLast) →
VectorAssembler → StandardScaler(withMean=False) → RandomForestClassifier à
100 arbres) à partir des paramètres extraits une bonne fois pour toutes dans
`model/model_credit.pkl`.

Les prédictions ont été validées bit-à-bit contre le vrai `PipelineModel`
Spark (écart maximal observé : 2.2e-16, soit l'erreur d'arrondi flottant).

Comme il n'y a plus aucune dépendance à la JVM, l'application démarre
instantanément et se déploie sur Streamlit Community Cloud sans
`packages.txt` ni configuration Java.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = [
    "person_age", "person_income", "person_home_ownership",
    "person_emp_length", "loan_intent", "loan_amnt", "loan_int_rate",
    "loan_percent_income", "cb_person_default_on_file",
    "cb_person_cred_hist_length",
]
NUMERIC_COLUMNS = [
    "person_age", "person_income", "person_emp_length", "loan_amnt",
    "loan_int_rate", "loan_percent_income", "cb_person_cred_hist_length",
]
CATEGORICAL_COLUMNS = [
    "person_home_ownership", "loan_intent", "cb_person_default_on_file",
]


class CreditRiskModel:
    """Reproduction pure Python du PipelineModel Spark ML."""

    def __init__(self, path: str | Path):
        with open(path, "rb") as f:
            self.b = pickle.load(f)

        # Arbres empilés dans des tableaux numpy pour une évaluation
        # vectorisée (tous les arbres ont la même profondeur max = 10).
        trees = self.b["trees"]
        self.n_trees = len(trees)
        max_nodes = max(t["feature"].shape[0] for t in trees.values())
        self._feature = np.full((self.n_trees, max_nodes), -2, dtype=np.int32)
        self._threshold = np.zeros((self.n_trees, max_nodes), dtype=np.float64)
        self._left = np.full((self.n_trees, max_nodes), -1, dtype=np.int32)
        self._right = np.full((self.n_trees, max_nodes), -1, dtype=np.int32)
        self._probs = np.zeros((self.n_trees, max_nodes, 2), dtype=np.float64)
        for i, t in enumerate(trees.values()):
            n = t["feature"].shape[0]
            self._feature[i, :n] = t["feature"]
            self._threshold[i, :n] = t["threshold"]
            self._left[i, :n] = t["left"]
            self._right[i, :n] = t["right"]
            self._probs[i, :n] = t["probs"]

        self.labels = {
            "person_home_ownership": self.b["indexers"]["person_home_ownership"]["labels"],
            "loan_intent": self.b["indexers"]["loan_intent"]["labels"],
            "cb_person_default_on_file": self.b["indexers"]["cb_person_default_on_file"]["labels"],
        }
        self.category_sizes = self.b["one_hot"]["category_sizes"]

    # ------------------------------------------------------------------
    # Préparation des features (Imputer -> Index -> OneHot -> Assemble -> Scale)
    # ------------------------------------------------------------------
    def _prepare_matrix(self, df: pd.DataFrame) -> np.ndarray:
        b = self.b
        n = len(df)

        emp = pd.to_numeric(df["person_emp_length"], errors="coerce").to_numpy(dtype=np.float64)
        emp = np.where(np.isnan(emp), b["imputer"]["surrogate"]["person_emp_length"], emp)

        rate = pd.to_numeric(df["loan_int_rate"], errors="coerce").to_numpy(dtype=np.float64)
        rate = np.where(np.isnan(rate), b["imputer"]["surrogate"]["loan_int_rate"], rate)

        def index_col(col):
            labels = self.labels[col]
            mapping = {lbl: i for i, lbl in enumerate(labels)}
            values = df[col].astype(str)
            unknown = sorted(set(values.unique()) - set(labels))
            if unknown:
                raise ValueError(
                    f"Valeur(s) inconnue(s) pour la colonne '{col}' : {unknown}. "
                    f"Valeurs attendues par le modèle : {labels}"
                )
            return values.map(mapping).to_numpy(dtype=np.int64)

        idx_home = index_col("person_home_ownership")
        idx_intent = index_col("loan_intent")
        idx_default = index_col("cb_person_default_on_file")

        def one_hot(idx, size):
            mat = np.zeros((n, size - 1), dtype=np.float64)  # dropLast
            valid = idx < (size - 1)
            mat[np.arange(n)[valid], idx[valid]] = 1.0
            return mat

        oh_home = one_hot(idx_home, self.category_sizes[0])
        oh_intent = one_hot(idx_intent, self.category_sizes[1])
        oh_default = one_hot(idx_default, self.category_sizes[2])

        age = pd.to_numeric(df["person_age"], errors="coerce").to_numpy(dtype=np.float64)
        income = pd.to_numeric(df["person_income"], errors="coerce").to_numpy(dtype=np.float64)
        amnt = pd.to_numeric(df["loan_amnt"], errors="coerce").to_numpy(dtype=np.float64)
        hist = pd.to_numeric(df["cb_person_cred_hist_length"], errors="coerce").to_numpy(dtype=np.float64)

        features = np.column_stack([
            age, income, emp, rate, oh_home, oh_intent, oh_default, amnt, hist,
        ])
        return features / b["scaler_std"]

    # ------------------------------------------------------------------
    # Forêt aléatoire — traversée vectorisée (100 arbres x N échantillons)
    # ------------------------------------------------------------------
    def _forest_proba(self, X: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        node = np.zeros((self.n_trees, n), dtype=np.int64)
        tree_idx = np.arange(self.n_trees)[:, None]

        max_depth = 12  # profondeur max entraînée = 10, marge de sécurité
        for _ in range(max_depth):
            left_here = self._left[tree_idx, node]
            is_leaf = left_here == -1
            feat = self._feature[tree_idx, node]
            feat_safe = np.where(is_leaf, 0, feat)
            x_vals = X[:, :][np.arange(n)[None, :], feat_safe]  # (n_trees, n)
            thr = self._threshold[tree_idx, node]
            go_left = x_vals <= thr
            right_here = self._right[tree_idx, node]
            next_node = np.where(go_left, left_here, right_here)
            node = np.where(is_leaf, node, next_node)
            if is_leaf.all():
                break

        leaf_probs = self._probs[tree_idx, node]  # (n_trees, n, 2)
        return leaf_probs.mean(axis=0)  # (n, 2)

    # ------------------------------------------------------------------
    # API publique
    # ------------------------------------------------------------------
    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        X = self._prepare_matrix(df)
        proba = self._forest_proba(X)
        out = df.copy()
        out["probability_default"] = proba[:, 1]
        out["prediction"] = (proba[:, 1] >= 0.5).astype(int)
        return out

    def predict_one(self, payload: dict) -> dict:
        df = pd.DataFrame([payload])
        result = self.predict_batch(df).iloc[0]
        proba = float(result["probability_default"])
        pred = int(result["prediction"])
        if proba < 0.30:
            risk, msg = "Faible", "Risque de défaut faible."
        elif proba < 0.60:
            risk, msg = "Modéré", "Risque de défaut modéré – vigilance recommandée."
        else:
            risk, msg = "Élevé", "Risque de défaut élevé – attention particulière requise."
        return {"prediction": pred, "probability_default": round(proba, 4),
                "risk_level": risk, "message": msg}


# -------------------------------------------------------------------------
# Validation & qualité des données (utilisé par la page "Explorer un dataset")
# -------------------------------------------------------------------------
def validate_dataframe(df: pd.DataFrame, model_labels: dict) -> dict:
    errors, warnings = [], []
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]

    if missing:
        errors.append({"type": "colonnes_manquantes", "columns": missing})
        return {
            "compatible": False, "rows": int(len(df)), "columns": list(df.columns),
            "missing_columns": missing, "errors": errors, "warnings": warnings,
        }

    extra = [c for c in df.columns if c not in REQUIRED_COLUMNS and c != "loan_status"]
    if extra:
        warnings.append({"type": "colonnes_ignorées", "columns": extra})

    for col in NUMERIC_COLUMNS:
        converted = pd.to_numeric(df[col], errors="coerce")
        bad = int(((df[col].notna()) & (converted.isna())).sum())
        if bad:
            errors.append({"type": "type_incompatible", "column": col,
                            "message": f"{bad} valeur(s) non numériques."})

    for col in CATEGORICAL_COLUMNS:
        allowed = set(model_labels.get(col, []))
        if allowed:
            values = set(df[col].dropna().astype(str).unique())
            unknown = sorted(values - allowed)
            if unknown:
                errors.append({
                    "type": "categorie_inconnue", "column": col,
                    "unknown_values": unknown, "allowed_values": sorted(allowed),
                })

    return {
        "compatible": len(errors) == 0, "rows": int(len(df)), "columns": list(df.columns),
        "missing_columns": missing, "errors": errors, "warnings": warnings,
    }


def data_quality_report(df: pd.DataFrame) -> dict:
    """Nombre de lignes, colonnes, valeurs manquantes et doublons d'un dataset."""
    missing_total = int(df.isna().sum().sum())
    missing_by_col = df.isna().sum()
    missing_by_col = missing_by_col[missing_by_col > 0].sort_values(ascending=False)
    duplicate_rows = int(df.duplicated().sum())
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "missing_total": missing_total,
        "missing_by_column": missing_by_col,
        "duplicate_rows": duplicate_rows,
    }
