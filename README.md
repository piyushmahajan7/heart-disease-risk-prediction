# Heart Disease Prediction — Real Large Dataset Version

> ⚠️ **Educational demo only — not a medical diagnosis.** This college
> project cannot confirm or rule out heart disease. For any health
> concern, consult a qualified doctor.

> ## 🚀 Live Demo
👉 [Try the app here](https://heart-disease-risk-prediction-piyushmahajan.streamlit.app/)

Same project structure, trained on **real data: 70,000 patient
examination records**.

## Dataset
- **Source:** Cardiovascular Disease dataset, Kaggle
  (https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset)
- **File:** `cardio_train.csv` — 70,000 rows, 11 features + target
- **Inputs:** Age, Sex, Height, Weight, SystolicBP, DiastolicBP,
  Cholesterol level, Glucose level, Smoking, Alcohol, Physical Activity
- **Calculated features:** BMI, Pulse Pressure, Mean Blood Pressure
  (computed from the inputs — nothing extra to enter)
- **Target:** `HeartDisease` (1 = disease present, 0 = absent),
  balanced almost exactly 50/50

Why different columns from the 918-row version? No real 50,000+ row
dataset exists with ChestPainType / Oldpeak / ST_Slope — those come from
small hospital stress-test studies (918 records is already five of them
merged). This dataset is the large **real** alternative.

## Model selection (not accuracy alone)
SVM and Logistic Regression were tuned on a validation split and compared
on recall, F1, ROC-AUC and false-negative cost, because missing a real
case is worse than a false alarm.

Test-set results (22,633 held-out records):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | False Negatives |
|---|---|---|---|---|---|---|
| SVM (RBF), tuned | 72.83% | 75.95% | 65.84% | 70.54% | 0.7892 | 3,818 |
| Logistic Regression, threshold 0.50 | 72.66% | 75.38% | 66.30% | 70.55% | 0.7894 | 3,767 |
| **Logistic Regression, deployed threshold 0.394** | **70.46%** | **66.70%** | **80.26%** | **72.85%** | **0.7894** | **2,206** |

**Winner: Logistic Regression.** It matches SVM on accuracy/F1/ROC-AUC,
has better recall and fewer missed cases, gives a probability score,
trains in seconds, and is easy to explain. The threshold was lowered
from 0.50 to 0.394 (highest validation threshold keeping recall ≥ 80%)
so the screening demo catches more true cases, accepting more false
alarms. Full numbers: `svm_vs_lr_evaluation.csv` / `.json`.

The deployed model is saved as **one pipeline** (`model_pipeline.pkl`):
scaler + model + threshold + feature list together, so preprocessing can
never mismatch the model.

## Files
| File | What it is |
|---|---|
| `cardio_train.csv` | Real dataset — 70,000 rows |
| `Heart_Disease_Prediction.ipynb` | Notebook, already executed with outputs |
| `app.py` | Streamlit app (educational wording, disclaimer shown) |
| `model_pipeline.pkl` | **Deployed** scaler + Logistic Regression pipeline |
| `columns.pkl` | Feature column list |
| `KNN_heart.pkl`, `scaler.pkl` | Comparison model files from the five-model study |
| `svm_vs_lr_evaluation.csv/.json` | Full SVM vs Logistic Regression evaluation |
| `Untitled.ipynb` | Empty notebook, as in the original set |

## How to run
```bash
pip install pandas numpy seaborn matplotlib scikit-learn joblib streamlit
streamlit run app.py
```
Keep `app.py` and `model_pipeline.pkl` in the same folder.
