# 🧬 Breast Cancer Diagnostic Dashboard

A Streamlit application for exploring the Wisconsin Breast Cancer Diagnostic
(WDBC) dataset, comparing multiple machine-learning classifiers, and
generating live, explainable malignancy predictions.

> **Medical Disclaimer:** This is an educational / portfolio decision-support
> tool. It is **not** a certified medical device and must never replace
> professional medical diagnosis or advice.

---

## Features

- **Prediction Tool** — manual per-feature input (pre-filled with dataset
  averages) or bulk paste, with a risk gauge, confidence score, color-coded
  result, and one-click JSON / CSV / PDF report export.
- **Batch Prediction** — upload a CSV of patient records and score them all
  at once, with a downloadable results file.
- **Dataset Explorer** — preview, summary statistics, missing-value and
  duplicate counts, target class balance, distribution and box plots,
  IQR-based outlier counts, and an interactive correlation heatmap.
- **Model Comparison** — 7 classifiers (Logistic Regression, Random Forest,
  Decision Tree, SVM, KNN, Naive Bayes, Gradient Boosting) trained and
  compared on Accuracy, Precision, Recall, F1, and ROC AUC, with ROC /
  Precision-Recall curves and a confusion matrix. The best model (by ROC AUC)
  is auto-selected as the default.
- **Explainability** — native feature importances for tree-based models,
  permutation importance for everything else, plus a plain-language summary
  of the top contributing features.
- **Prediction History** — session-scoped log of every prediction made, with
  CSV export and a clear/reset option.
- **Medical Info** — plain-language sections on risk factors, symptoms,
  prevention/screening, and when to consult a doctor.
- **Premium UI** — blue / white / teal medical theme, responsive layout,
  card-based sections, and a persistent sidebar with live model metrics.

## Installation

```bash
pip install -r requirements.txt
streamlit run hy.py
```

Make sure `data.csv` (the WDBC dataset) sits in the same directory as
`hy.py`.

## Project Structure

```
.
├── hy.py               # Full application (data, models, UI)
├── data.csv             # Wisconsin Breast Cancer Diagnostic dataset
├── requirements.txt      # Pinned, conflict-free dependencies
└── README.md
```

The app is intentionally kept as a single, well-organized file (functions
grouped by concern: data/training, prediction, visualization, and each UI
tab) rather than split across a `components/`/`utils/`/`models/` package —
that keeps import paths simple and avoids a common source of runtime errors
in small Streamlit projects. If you outgrow this later, the function
boundaries already in `hy.py` map cleanly onto separate modules.

## Models

Trained on an 80/20 stratified split with `StandardScaler`-normalized
features:

| Model | Notes |
|---|---|
| Logistic Regression | Fast, linear baseline |
| Random Forest | 200 trees |
| Decision Tree | Single tree, most interpretable |
| SVM (RBF kernel) | Probability estimates enabled |
| K-Nearest Neighbors | k = 7 |
| Naive Bayes | Gaussian |
| Gradient Boosting | scikit-learn's native implementation |

> XGBoost / LightGBM / CatBoost / SHAP were intentionally left out — they
> aren't in the original `requirements.txt` and add real install-time risk.
> Permutation importance (built into scikit-learn) is used for
> model-agnostic explainability instead.

## Future Improvements

- Persist trained models to disk instead of retraining on every cold start
- Split into a proper multi-module package once the app's scope grows further
- Add authentication for multi-user deployments
- Add SHAP-based explanations as an optional extra (`pip install shap`)

## Author

Built as a portfolio-ready demonstration of an end-to-end ML + Streamlit
healthcare application.

## License

For educational and demonstration purposes.
