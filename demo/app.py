"""
Home Credit Default Risk — Flask Web Application
Upload CSV → Get credit scores, anomaly scores, risk predictions → Download results
"""

from flask import Flask, request, render_template, send_file, jsonify
import pandas as pd
import numpy as np
import os
import io
import tempfile
from pipeline import CreditRiskPipeline

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024  # 200 MB max upload

# Initialize pipeline
pipeline = CreditRiskPipeline()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """Handle CSV upload and return predictions."""
    try:
        # Load models on first request
        if not pipeline.models_loaded:
            success = pipeline.load_models()
            if not success:
                return jsonify({
                    "error": "No models found. Please place model .joblib files in the artifacts/ directory."
                }), 500

        # Check file upload
        if "file" not in request.files:
            return jsonify({"error": "No file uploaded"}), 400

        file = request.files["file"]
        if file.filename == "":
            return jsonify({"error": "No file selected"}), 400

        if not file.filename.endswith(".csv"):
            return jsonify({"error": "Please upload a CSV file"}), 400

        # Read CSV
        df = pd.read_csv(file)
        print(f"\nReceived: {df.shape[0]} rows, {df.shape[1]} columns")

        # Run full pipeline (clean → detect anomalies → ensemble → score)
        results = pipeline.predict(df)

        # Save to temp file for download
        temp_dir = tempfile.gettempdir()
        output_path = os.path.join(temp_dir, "credit_risk_results.csv")
        results.to_csv(output_path, index=False)

        # Build summary statistics
        summary = {
            "total_applications": len(results),
            "avg_credit_score": int(results["Credit_Score"].mean()),
            "avg_default_prob": round(float(results["Probability_of_Default"].mean()), 4),
            "high_risk_count": int((results["Risk_Category"].isin(["High Risk", "Very High Risk"])).sum()),
            "low_risk_count": int((results["Risk_Category"] == "Low Risk").sum()),
            "medium_risk_count": int((results["Risk_Category"] == "Medium Risk").sum()),
            "anomaly_count": int((results["Anomaly_Score"] > results["Anomaly_Score"].quantile(0.95)).sum()),
            "risk_distribution": results["Risk_Category"].value_counts().to_dict(),
            "credit_score_min": int(results["Credit_Score"].min()),
            "credit_score_max": int(results["Credit_Score"].max()),
        }

        # Return preview + summary
        preview = results.head(50).to_dict(orient="records")

        return jsonify({
            "success": True,
            "summary": summary,
            "preview": preview,
            "download_ready": True,
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/download")
def download():
    """Download the results CSV."""
    temp_dir = tempfile.gettempdir()
    output_path = os.path.join(temp_dir, "credit_risk_results.csv")

    if not os.path.exists(output_path):
        return jsonify({"error": "No results to download. Run predictions first."}), 404

    return send_file(
        output_path,
        mimetype="text/csv",
        as_attachment=True,
        download_name="credit_risk_results.csv"
    )


@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "models_loaded": pipeline.models_loaded,
        "ensemble_weights": pipeline.WEIGHTS,
    })


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  CreditScope")
    print("=" * 60)
    print(f"  Artifacts dir: {os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'artifacts2'))}")
    print(f"  Ensemble:      LightGBM Tuned (0.45) + CatBoost (0.40) + LR (0.15)")
    print(f"  Open in browser: http://localhost:5000")
    print("=" * 60 + "\n")

    port = int(os.environ.get("PORT", 5000))
    app.run(debug=False, host="0.0.0.0", port=port)
