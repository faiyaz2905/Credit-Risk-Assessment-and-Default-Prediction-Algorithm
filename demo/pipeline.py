"""
Home Credit Default Risk — Complete Prediction Pipeline
========================================================
This pipeline handles:
  1. Data cleaning (DAYS_EMPLOYED fix, drop >60% null cols, fill missing, label encode)
  2. Anomaly detection (Isolation Forest)
  3. Ensemble prediction (LightGBM Tuned 0.45 + CatBoost 0.40 + LR 0.15)
  4. Credit score generation (300-850 FICO-like range)

Input:  Raw CSV (application_test.csv) OR already-cleaned CSV
Output: DataFrame with SK_ID_CURR, probability, credit score, risk category
"""

import os
import warnings
import numpy as np
import pandas as pd
import joblib

warnings.filterwarnings("ignore")

# ─── Paths ───────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ART_DIR = os.path.join(os.path.dirname(BASE_DIR), "artifacts2")

if not os.path.exists(ART_DIR):
    ART_DIR = os.path.join(BASE_DIR, "..", "artifacts2")
if not os.path.exists(ART_DIR):
    ART_DIR = os.path.join(BASE_DIR, "artifacts2")


def _safe_load(filename):
    """Load a joblib file from artifacts directory."""
    path = os.path.join(ART_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model file not found: {path}\n"
            f"Please download model artifacts from Colab and place them in: {ART_DIR}"
        )
    return joblib.load(path)


class CreditRiskPipeline:
    """
    End-to-end pipeline for credit risk prediction.

    Stages:
        1. clean()        - Fix anomalies, drop high-null cols, fill missing, encode
        2. load_models()  - Load saved model artifacts from disk
        3. predict()      - Run ensemble and generate credit scores

    Usage:
        pipeline = CreditRiskPipeline()
        results_df = pipeline.predict(input_df)
    """

    # Columns to drop if >60% missing (learned from training data)
    HIGH_NULL_THRESHOLD = 0.60

    # Ensemble weights (based on test set results)
    # LightGBM Tuned: ROC-AUC 0.7817, PR-AUC 0.2795
    # CatBoost:       ROC-AUC 0.7805, PR-AUC 0.2779
    # LR:             ROC-AUC 0.7591, PR-AUC 0.2396
    WEIGHTS = {
        "lgbm_tuned": 0.45,
        "catboost": 0.40,
        "lr": 0.15,
    }

    def __init__(self):
        self.models_loaded = False

        # Model slots
        self.lr_pipe = None
        self.lr_threshold = None

        self.lgbm_tuned_model = None
        self.lgbm_tuned_threshold = None
        self.lgbm_tuned_cat_cols = []

        self.cat_model = None
        self.cat_threshold = None
        self.cat_cols_cb = []

        # Anomaly detection
        self.anom_pre = None
        self.iso_forest = None

        # Column lists (saved from training data)
        self.train_columns = None

    # ══════════════════════════════════════════════════════════════════════
    # 1) DATA CLEANING
    # ══════════════════════════════════════════════════════════════════════

    def clean(self, df):
        """
        Clean raw input data. Handles both raw and already-cleaned CSVs.

        Steps:
            - Fix DAYS_EMPLOYED anomaly (365243 → NaN)
            - Drop columns with >60% missing values
            - Fill numeric nulls with median
            - Fill categorical nulls with mode
            - Label-encode categorical columns
            - Remove FLAG_DOCUMENT columns (mostly noise)
        """
        df = df.copy()
        print(f"  Cleaning: {df.shape[0]} rows, {df.shape[1]} columns")

        # ── Fix DAYS_EMPLOYED sentinel value ──────────────────────────────
        if "DAYS_EMPLOYED" in df.columns:
            df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(365243, np.nan)

        # ── Drop columns with too many nulls ─────────────────────────────
        null_pct = df.isnull().mean()
        high_null_cols = null_pct[null_pct > self.HIGH_NULL_THRESHOLD].index.tolist()

        # Don't drop SK_ID_CURR or TARGET
        high_null_cols = [c for c in high_null_cols if c not in ["SK_ID_CURR", "TARGET"]]
        if high_null_cols:
            df = df.drop(columns=high_null_cols, errors="ignore")
            print(f"  Dropped {len(high_null_cols)} columns with >{self.HIGH_NULL_THRESHOLD*100:.0f}% missing")

        # ── Drop mostly-noise FLAG_DOCUMENT columns ──────────────────────
        flag_doc_cols = [c for c in df.columns if c.startswith("FLAG_DOCUMENT_")]
        if flag_doc_cols:
            df = df.drop(columns=flag_doc_cols, errors="ignore")

        # ── Fill missing values ──────────────────────────────────────────
        cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        # Don't touch ID and target
        num_cols = [c for c in num_cols if c not in ["SK_ID_CURR", "TARGET"]]

        for c in cat_cols:
            mode_val = df[c].mode()
            df[c] = df[c].fillna(mode_val[0] if len(mode_val) > 0 else "Unknown")

        for c in num_cols:
            df[c] = df[c].fillna(df[c].median())

        # ── Label encode categoricals ────────────────────────────────────
        from sklearn.preprocessing import LabelEncoder

        for c in cat_cols:
            le = LabelEncoder()
            df[c] = le.fit_transform(df[c].astype(str))

        # ── Replace infinities ───────────────────────────────────────────
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.fillna(0)

        print(f"  Cleaned:  {df.shape[0]} rows, {df.shape[1]} columns")
        return df

    # ══════════════════════════════════════════════════════════════════════
    # 2) LOAD MODELS
    # ══════════════════════════════════════════════════════════════════════

    def load_models(self):
        """Load all saved model artifacts from the artifacts/ directory."""
        print(f"Loading models from: {ART_DIR}")

        # ── Logistic Regression ──────────────────────────────────────────
        try:
            lr_payload = _safe_load("lr_pipeline.joblib")
            self.lr_pipe = lr_payload["pipeline"]
            self.lr_threshold = lr_payload["threshold"]
            print("  ✓ Logistic Regression loaded (threshold={:.4f})".format(self.lr_threshold))
        except FileNotFoundError:
            print("  ✗ Logistic Regression not found (will skip)")

        # ── LightGBM Tuned ───────────────────────────────────────────────
        try:
            lgbm_t = _safe_load("lgbm_tuned_payload.joblib")
            self.lgbm_tuned_model = lgbm_t["model"]
            self.lgbm_tuned_threshold = lgbm_t["threshold"]
            self.lgbm_tuned_cat_cols = lgbm_t.get("cat_cols", [])
            print("  ✓ LightGBM Tuned loaded (threshold={:.4f})".format(self.lgbm_tuned_threshold))
        except FileNotFoundError:
            print("  ✗ LightGBM Tuned not found (will skip)")

        # ── CatBoost ─────────────────────────────────────────────────────
        try:
            cat_payload = _safe_load("catboost_payload.joblib")
            self.cat_model = cat_payload["model"]
            self.cat_threshold = cat_payload["threshold"]
            self.cat_cols_cb = cat_payload.get("cat_cols", [])
            print("  ✓ CatBoost loaded (threshold={:.4f})".format(self.cat_threshold))
        except FileNotFoundError:
            print("  ✗ CatBoost not found (will skip)")

        # ── Anomaly detector ─────────────────────────────────────────────
        try:
            self.anom_pre = _safe_load("anom_numeric_preprocess.joblib")
            self.iso_forest = _safe_load("isolation_forest.joblib")
            print("  ✓ Anomaly detector loaded")
        except FileNotFoundError:
            print("  ✗ Anomaly detector not found (will skip)")

        # ── Summary ──────────────────────────────────────────────────────
        self.models_loaded = True
        available = sum([
            self.lr_pipe is not None,
            self.lgbm_tuned_model is not None,
            self.cat_model is not None,
        ])
        print(f"\n  {available}/3 models ready for ensemble.")
        return available > 0

    # ══════════════════════════════════════════════════════════════════════
    # 3) ANOMALY DETECTION
    # ══════════════════════════════════════════════════════════════════════

    def _add_anomaly_features(self, X):
        """Add Isolation Forest anomaly score and flag."""
        if self.anom_pre is None or self.iso_forest is None:
            X["ANOMALY_SCORE"] = 0.0
            X["ANOMALY_FLAG"] = 0
            return X

        try:
            X_num = self.anom_pre.transform(X)
            anomaly_score = -self.iso_forest.decision_function(X_num)
            anomaly_flag = (self.iso_forest.predict(X_num) == -1).astype("int8")
            X["ANOMALY_SCORE"] = anomaly_score
            X["ANOMALY_FLAG"] = anomaly_flag
        except Exception as e:
            print(f"  Warning: Anomaly detection failed ({e}), using defaults")
            X["ANOMALY_SCORE"] = 0.0
            X["ANOMALY_FLAG"] = 0

        return X

    # ══════════════════════════════════════════════════════════════════════
    # 4) FEATURE ALIGNMENT
    # ══════════════════════════════════════════════════════════════════════

    def _align_features(self, X, expected_features, model_name="Model"):
        """
        Align test DataFrame to match training features.
        - Missing columns → added as 0 (feature not available)
        - Extra columns → removed
        - Column order → matched to training order
        """
        X_aligned = X.copy()
        current_cols = set(X_aligned.columns)
        expected_cols = set(expected_features)

        missing = expected_cols - current_cols
        extra = current_cols - expected_cols

        for col in missing:
            X_aligned[col] = 0

        X_aligned = X_aligned[expected_features]

        if missing:
            print(f"  {model_name}: added {len(missing)} missing cols, dropped {len(extra)} extra")

        return X_aligned

    # ══════════════════════════════════════════════════════════════════════
    # 5) CREDIT SCORES & RISK
    # ══════════════════════════════════════════════════════════════════════

    def _probability_to_credit_score(self, prob_default):
        """
        Convert probability of default to a credit score (100-600 range).
        Lower probability → Higher credit score.
        """
        return np.clip(np.round(100 + (1 - prob_default) * 500), 100, 600).astype(int)

    def _get_risk_category(self, prob_default):
        """Assign risk categories based on default probability."""
        conditions = [
            prob_default < 0.10,
            prob_default < 0.25,
            prob_default < 0.50,
        ]
        choices = ["Low Risk", "Medium Risk", "High Risk"]
        return np.select(conditions, choices, default="Very High Risk")

    # ══════════════════════════════════════════════════════════════════════
    # 5) PREDICT (main entry point)
    # ══════════════════════════════════════════════════════════════════════

    def predict(self, df):
        """
        Run the full pipeline: clean → anomaly detect → ensemble predict → score.

        Args:
            df: pandas DataFrame (raw or cleaned CSV)

        Returns:
            DataFrame with columns:
                SK_ID_CURR, Probability_of_Default, Credit_Score,
                Anomaly_Score, Risk_Category, Prediction
        """
        if not self.models_loaded:
            self.load_models()

        # ── Detect if data is raw or already cleaned ─────────────────────
        cat_cols_present = df.select_dtypes(include=["object", "category"]).columns
        needs_cleaning = len(cat_cols_present) > 0 or "FLAG_DOCUMENT_2" in df.columns

        if needs_cleaning:
            print("  Raw data detected — running data cleaning...")
            df = self.clean(df)
        else:
            print("  Pre-cleaned data detected — skipping cleaning.")

        # ── Preserve IDs ─────────────────────────────────────────────────
        id_col = "SK_ID_CURR"
        ids = df[id_col].values if id_col in df.columns else np.arange(len(df))

        # ── Prepare features ─────────────────────────────────────────────
        drop_cols = [id_col, "TARGET"]
        X = df.drop(columns=[c for c in drop_cols if c in df.columns])

        # ── Add anomaly features ─────────────────────────────────────────
        try:
            if self.anom_pre is not None and hasattr(self.anom_pre, 'feature_names_in_'):
                X_anom = self._align_features(X, self.anom_pre.feature_names_in_, "Anomaly")
                X_anom = self._add_anomaly_features(X_anom)
                anomaly_scores = X_anom["ANOMALY_SCORE"].values.copy()
            else:
                X = self._add_anomaly_features(X)
                anomaly_scores = X["ANOMALY_SCORE"].values.copy()
        except Exception as e:
            print(f"  Warning: Anomaly detection skipped ({e})")
            anomaly_scores = np.zeros(len(X))

        # ══════════════════════════════════════════════════════════════════
        # ENSEMBLE PREDICTIONS
        # Weights: LightGBM Tuned 0.45 + CatBoost 0.40 + LR 0.15
        # ══════════════════════════════════════════════════════════════════
        probas = []
        weights = []

        # ── LightGBM Tuned (weight: 0.45) — Best model ──────────────────
        if self.lgbm_tuned_model is not None:
            try:
                lgbm_features = self.lgbm_tuned_model.feature_name_
                X_lgbm = self._align_features(X, lgbm_features, "LightGBM")
                for c in self.lgbm_tuned_cat_cols:
                    if c in X_lgbm.columns:
                        X_lgbm[c] = X_lgbm[c].astype("category")

                p = self.lgbm_tuned_model.predict_proba(X_lgbm)[:, 1]
                probas.append(p)
                weights.append(self.WEIGHTS["lgbm_tuned"])
                print("  ✓ LightGBM Tuned: predicted (weight={})".format(self.WEIGHTS["lgbm_tuned"]))
            except Exception as e:
                print(f"  ✗ LightGBM Tuned failed: {e}")

        # ── CatBoost (weight: 0.40) ─────────────────────────────────────
        if self.cat_model is not None:
            try:
                catboost_features = self.cat_model.feature_names_
                X_cb = self._align_features(X, catboost_features, "CatBoost")
                for c in self.cat_cols_cb:
                    if c in X_cb.columns:
                        X_cb[c] = X_cb[c].astype("object").fillna("Unknown")

                p = self.cat_model.predict_proba(X_cb)[:, 1]
                probas.append(p)
                weights.append(self.WEIGHTS["catboost"])
                print("  ✓ CatBoost: predicted (weight={})".format(self.WEIGHTS["catboost"]))
            except Exception as e:
                print(f"  ✗ CatBoost failed: {e}")

        # ── Logistic Regression (weight: 0.15) ───────────────────────────
        if self.lr_pipe is not None:
            try:
                lr_features = self.lr_pipe[0].feature_names_in_
                X_lr = self._align_features(X, lr_features, "LR")
                p = self.lr_pipe.predict_proba(X_lr)[:, 1]
                probas.append(p)
                weights.append(self.WEIGHTS["lr"])
                print("  ✓ Logistic Regression: predicted (weight={})".format(self.WEIGHTS["lr"]))
            except Exception as e:
                try:
                    p = self.lr_pipe.predict_proba(X)[:, 1]
                    probas.append(p)
                    weights.append(self.WEIGHTS["lr"])
                    print("  ✓ Logistic Regression: predicted (weight={})".format(self.WEIGHTS["lr"]))
                except Exception as e2:
                    print(f"  ✗ Logistic Regression failed: {e2}")

        # ── Fallback ─────────────────────────────────────────────────────
        if not probas:
            raise RuntimeError(
                "No models could generate predictions!\n"
                "Make sure .joblib files are in: " + ART_DIR
            )

        # ── Weighted average ─────────────────────────────────────────────
        weights = np.array(weights)
        weights = weights / weights.sum()  # Normalize in case a model was skipped

        ensemble_prob = np.zeros(len(X))
        for p, w in zip(probas, weights):
            ensemble_prob += w * p

        print(f"\n  Ensemble complete ({len(probas)} models used)")

        # ══════════════════════════════════════════════════════════════════
        # BUILD RESULTS
        # ══════════════════════════════════════════════════════════════════
        credit_scores = self._probability_to_credit_score(ensemble_prob)
        risk_categories = self._get_risk_category(ensemble_prob)
        anomaly_reasons = self._explain_anomalies(df, anomaly_scores)
        
        # ── Explain Risk (SHAP) ──────────────────────────────────────────
        risk_factors = [""] * len(df)
        if self.lgbm_tuned_model is not None:
             # Use LightGBM for explanations (it's the main model)
             risk_factors = self._explain_risk_with_shap(self.lgbm_tuned_model, X_lgbm)

        # Optimal threshold from validation set (best F1)
        avg_threshold = np.mean([
            t for t in [self.lgbm_tuned_threshold, self.cat_threshold, self.lr_threshold]
            if t is not None
        ]) if any([self.lgbm_tuned_threshold, self.cat_threshold, self.lr_threshold]) else 0.50

        results = pd.DataFrame({
            "SK_ID_CURR": ids,
            "Probability_of_Default": np.round(ensemble_prob, 4),
            "Credit_Score": credit_scores,
            "Risk_Category": risk_categories,
            "Risk_Factors": risk_factors,
            "Anomaly_Score": np.round(anomaly_scores, 4),
            "Anomaly_Reason": anomaly_reasons,
            "Prediction": (ensemble_prob >= avg_threshold).astype(int),
        })

        # Sort by risk (highest first)
        results = results.sort_values("Probability_of_Default", ascending=False)
        results = results.reset_index(drop=True)

        print(f"  Results: {len(results)} applications scored")
        print(f"  Credit Score range: {results['Credit_Score'].min()} - {results['Credit_Score'].max()}")
        print(f"  High Risk: {(results['Risk_Category'].isin(['High Risk', 'Very High Risk'])).sum()}")

        return results
    
    def _explain_risk_with_shap(self, model, X):
        """
        Get top 2 features contributing to high risk using LightGBM built-in SHAP.
        """
        try:
            # Access the underlying booster
            booster = model.booster_
            
            # Predict contributions (SHAP values)
            # Returns matrix: (rows, features + 1 bias)
            shap_values = booster.predict(X, pred_contrib=True)
            shap_vals_only = shap_values[:, :-1] # Drop bias column
            
            feature_names = model.feature_name_
            explanations = []
            
            for i in range(len(X)):
                row_shap = shap_vals_only[i]
                
                # Get indices of highest positive SHAP values (pushing risk UP)
                # We want features that make the loan risky
                top_indices = np.argsort(row_shap)[::-1][:2]
                
                factors = []
                for idx in top_indices:
                    # Example feature name handling (cleaner display)
                    feat = feature_names[idx]
                    
                    # Only calculate if it's contributing to risk (> 0)
                    if row_shap[idx] > 0:
                        # Clean up feature names for display
                        readable_feat = feat.replace('AMT_', '').replace('_', ' ').title()
                        readable_feat = readable_feat.replace('Curr', '').strip()
                        factors.append(readable_feat)
                
                if factors:
                    explanations.append(", ".join(factors))
                else:
                    explanations.append("Good History") # No strong risk factors
            
            return explanations
            
        except Exception as e:
            print(f"  Warning: SHAP explanation failed: {e}")
            return ["n/a"] * len(X)

    def _explain_anomalies(self, df, scores):
        """
        Explain why a row is anomalous by comparing key features to training medians.
        """
        reasons = []
        # Approximate medians from training data (hardcoded for speed/simplicity)
        medians = {
            "AMT_INCOME_TOTAL": 147150.0,
            "AMT_CREDIT": 513531.0,
            "AMT_ANNUITY": 24903.0,
            "AMT_GOODS_PRICE": 450000.0,
            "CNT_CHILDREN": 0.0,
            "DAYS_BIRTH": -15750.0,   # ~43 years old
            "DAYS_EMPLOYED": -1213.0  # ~3.3 years work experience
        }

        # Need to align df columns with what we expect for explanation
        # Use simple iteration for now as df size is manageable in batch
        for i, score in enumerate(scores):
            # score > 0 means anomaly in Isolation Forest (if using decision_function inverted)
            # Standard IF: predict returns -1 for anomaly.
            # Here pipeline sets score = -decision_function. So higher is more anomalous.
            # Let's assume score > 0 is anomalous based on previous logic.
            
            # Correction: In pipeline we do: anomaly_score = -decision_function
            # IF output is positive for normal, negative for anomaly.
            # So -decision_function is positive for anomaly.
            
            # Simple threshold check (usually 0 is the split)
            if score <= 0:  
                reasons.append("")
                continue

            # Check if index exists
            if i >= len(df):
                reasons.append("")
                continue

            row = df.iloc[i]
            top_reason = ""
            max_deviation = 0.0

            for col, med in medians.items():
                if col in row.index:
                    val = row[col]
                    # Calculate relative deviation
                    if pd.isna(val): continue
                    
                    if med == 0:
                        diff = abs(val) 
                    else:
                        diff = abs(val - med) / abs(med)
                    
                    # We look for significant deviations (e.g. > 150%)
                    if diff > max_deviation and diff > 1.5: 
                        max_deviation = diff
                        if col == "days_birth" or col == "DAYS_BIRTH":
                            age = int(abs(val) / 365)
                            top_reason = f"Age {age} (Avg ~43)"
                        elif col == "days_employed" or col == "DAYS_EMPLOYED":
                            years = int(abs(val) / 365)
                            top_reason = f"Work Exp {years}y (Avg ~3y)"
                        elif col == "cnt_children" or col == "CNT_CHILDREN":
                            top_reason = f"{int(val)} Children"
                        elif "AMT" in col:
                            top_reason = f"{col} {val:,.0f} (Avg {med:,.0f})"
                        else:
                            top_reason = f"{col} {val}"
            
            if top_reason:
                reasons.append(top_reason)
            else:
                reasons.append("Complex Pattern")
        
        return reasons



# ═══════════════════════════════════════════════════════════════════════════════
# Quick test
# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    pipeline = CreditRiskPipeline()
    pipeline.load_models()
    print("\nPipeline ready for predictions!")
    print(f"Ensemble weights: {pipeline.WEIGHTS}")
