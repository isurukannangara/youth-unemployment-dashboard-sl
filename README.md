# 📊 Youth Unemployment Patterns in Sri Lanka
### Interactive Streamlit Dashboard — Individual Contribution

This is an individual data science project built as part of a group study on youth unemployment in Sri Lanka. The dashboard explores patterns in youth unemployment using data from the **Labour Force Survey (LFS) 2023**, conducted by the Department of Census and Statistics of Sri Lanka.

The individual contribution focuses on implementing a **SMOTE + Decision Tree model** to better handle class imbalance in unemployment prediction — an improvement over the group's weighted logistic regression approach.

---

## 🚀 Live Dashboard

👉 [Open the Dashboard](https://your-app-name.streamlit.app) ← *(update this link after deploying)*

---

## 📁 Project Structure

```
youth-unemployment-dashboard-sl/
│
├── app.py                                        # Main Streamlit application
├── requirements.txt                              # Python dependencies
├── run_app.bat                                   # Windows batch file to run locally
├── LFS-2023-25-Percent-Data-Without-Computer.csv # Dataset (LFS 2023, 25% sample)
└── README.md                                     # Project documentation
```

---

## 📋 Dashboard Pages

The app has 5 pages accessible from the sidebar:

| Page | Description |
|------|-------------|
| 🏠 **Home** | Project overview and dataset summary |
| 🔍 **Data Explorer** | Filter and explore the dataset interactively |
| 📈 **Visualisations** | Unemployment patterns by gender, sector, district, province, and education |
| 🤖 **Logistic Regression** | Weighted logistic regression model for unemployment classification |
| 🆕 **SMOTE + Decision Tree** | Individual contribution — SMOTE applied to handle class imbalance, followed by a Decision Tree classifier with model comparison |

---

## 🧠 Individual Contribution — SMOTE + Decision Tree

The LFS 2023 dataset has a significant class imbalance — there are far more employed youth (1,239) than unemployed youth (189). This causes standard models to over-predict the majority class (Employed).

**Approach:**
- Applied **SMOTE (Synthetic Minority Oversampling Technique)** to balance the training data by generating synthetic unemployed samples
- Trained a **Decision Tree classifier** on the balanced data
- Compared results against the group's **Weighted Logistic Regression** model using accuracy, recall, precision, F1-score, and confusion matrices
- Visualised **feature importance** to identify the strongest predictors of youth unemployment

---

## 📦 Requirements

```
streamlit
pandas
numpy
plotly
scikit-learn
statsmodels
imbalanced-learn
```

Install all dependencies with:
```bash
pip install -r requirements.txt
```

---

## ▶️ Run Locally

**Option 1 — Command line:**
```bash
streamlit run app.py
```

**Option 2 — Windows batch file:**
```
Double-click run_app.bat
```

> ⚠️ Make sure the dataset file `LFS-2023-25-Percent-Data-Without-Computer.csv` is in the same folder as `app.py`

---

## 📊 Dataset

- **Source:** Labour Force Survey (LFS) 2023 — Department of Census and Statistics, Sri Lanka
- **Target group:** Youth aged 15–29
- **Key variables:** Age, sex, sector, district, province, education level, employment status

---

## 🛠️ Tools & Libraries

- **Python** — Core programming language
- **Streamlit** — Interactive web dashboard
- **Pandas & NumPy** — Data manipulation
- **Plotly** — Interactive visualisations
- **Scikit-learn** — Machine learning models
- **Statsmodels** — Statistical modelling
- **Imbalanced-learn** — SMOTE implementation

---
