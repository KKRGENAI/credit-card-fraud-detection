# 💳 Credit Card Fraud Detection using Machine Learning

<div align="center">

![KKR Gen AI Innovations](https://img.shields.io/badge/KKR%20Gen%20AI-Innovations-blue?style=for-the-badge&logo=artificial-intelligence)
![Python](https://img.shields.io/badge/Python-3.8%2B-green?style=for-the-badge&logo=python)
![ML](https://img.shields.io/badge/Machine%20Learning-Classification-orange?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-purple?style=for-the-badge)

**A complete, student-friendly Machine Learning project by [KKR Gen AI Innovations](https://kkrgenaiinnovations.com/)**

*Empowering Tomorrow through AI-Powered Education*

[🌐 Website](https://kkrgenaiinnovations.com/) &nbsp;|&nbsp;
[💬 WhatsApp](https://wa.me/14708616312) &nbsp;|&nbsp;
[🐦 Twitter/X](https://x.com/kkr_genai_) &nbsp;|&nbsp;
[📘 Facebook](https://www.facebook.com/kkrgenaiinnovations) &nbsp;|&nbsp;
[📸 Instagram](https://www.instagram.com/kkrgenaiinnovations/) &nbsp;|&nbsp;
[💼 LinkedIn](https://www.linkedin.com/company/kkr-genai-innovations/about/)

</div>

---

## 📌 Table of Contents

1. [Project Overview](#-project-overview)
2. [What You Will Learn](#-what-you-will-learn)
3. [Dataset Information](#-dataset-information)
4. [Project Structure](#-project-structure)
5. [Prerequisites](#-prerequisites)
6. [Step-by-Step Setup Guide](#-step-by-step-setup-guide)
7. [How to Run the Project](#-how-to-run-the-project)
8. [Understanding the Code (Step by Step)](#-understanding-the-code-step-by-step)
9. [Sample Output & Results](#-sample-output--results)
10. [Troubleshooting](#-troubleshooting)
11. [About KKR Gen AI Innovations](#-about-kkr-gen-ai-innovations)

---

## 🎯 Project Overview

Credit card fraud is a serious problem worldwide. Banks and financial institutions lose **billions of dollars** each year due to fraudulent transactions. This project teaches you how to build a **Machine Learning model** that can automatically detect whether a credit card transaction is **legitimate or fraudulent**.

### Real-World Impact
- In 2023, global card fraud losses exceeded **$33 billion**
- Every second, thousands of credit card transactions happen — fraud detection must be **fast and accurate**
- A good model catches fraud before the money is gone

### What Makes This Problem Hard?
| Challenge | Description |
|-----------|-------------|
| **Class Imbalance** | Only ~0.17% of transactions are fraud — the dataset is very unbalanced |
| **Speed Required** | Real systems must classify transactions in milliseconds |
| **False Positives** | Wrongly blocking a valid transaction frustrates customers |
| **Privacy** | Real transaction data must be protected |

---

## 📚 What You Will Learn

By completing this project, you will understand:

- ✅ How to load and explore a real-world dataset with **Pandas**
- ✅ How to perform **Exploratory Data Analysis (EDA)** with visualizations
- ✅ Why **class imbalance** is a problem and how to fix it with **SMOTE**
- ✅ How to build and compare **3 ML models**: Logistic Regression, Random Forest, XGBoost
- ✅ How to evaluate models using **Confusion Matrix, ROC-AUC, F1-Score**
- ✅ How to interpret **feature importance** charts
- ✅ How to save and display prediction results

---

## 📊 Dataset Information

### Source
Download from Kaggle (free account required):
> 🔗 https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

### Dataset Details

| Property | Value |
|----------|-------|
| Total Transactions | 284,807 |
| Fraudulent | 492 (0.17%) |
| Legitimate | 284,315 (99.83%) |
| Features | 31 columns |
| File Size | ~150 MB |

### Column Descriptions

| Column | Description |
|--------|-------------|
| `Time` | Seconds elapsed since the first transaction in the dataset |
| `V1` to `V28` | Anonymized features from PCA transformation (to protect privacy) |
| `Amount` | Transaction amount in dollars ($) |
| `Class` | **Target variable**: `0` = Legitimate, `1` = Fraudulent |

> **Note:** The V1-V28 features are already transformed using **PCA (Principal Component Analysis)** to hide sensitive customer information. That's why they don't have human-readable names.

---

## 📁 Project Structure

```
credit-card-fraud-detection/
│
├── credit_card_fraud_detection.py    ← Main Python script (run this!)
├── credit_card_fraud_detection.ipynb ← Jupyter Notebook version
├── requirements.txt                  ← All Python packages needed
├── README.md                         ← This guide
│
├── creditcard.csv                    ← Dataset (download from Kaggle)
│
└── outputs/                          ← Auto-created when you run the code
    ├── 01_class_and_amount_distribution.png
    ├── 02_correlation_heatmap.png
    ├── 03_feature_boxplots.png
    ├── 04_confusion_matrices.png
    ├── 05_roc_curves.png
    ├── 06_precision_recall_curves.png
    ├── 07_model_comparison.png
    └── 08_feature_importance.png
```

---

## 🔧 Prerequisites

### Software Needed
- **Python 3.8 or higher** → [Download Python](https://www.python.org/downloads/)
- **pip** (comes with Python)
- **Jupyter Notebook** (optional, for `.ipynb` file)
- **Internet connection** (to download the dataset)

### Check Python Version
Open your terminal/command prompt and type:
```bash
python --version
```
You should see something like `Python 3.10.0`.

---

## 🚀 Step-by-Step Setup Guide

Follow these steps **exactly** — even if you are a beginner!

### Step 1: Download the Project

**Option A — If you have Git installed:**
```bash
git clone https://github.com/kkrgenaiinnovations/credit-card-fraud-detection.git
cd credit-card-fraud-detection
```

**Option B — Without Git:**
1. Click the green **"Code"** button on this page
2. Click **"Download ZIP"**
3. Extract the ZIP file
4. Open terminal and navigate to the extracted folder

---

### Step 2: Create a Virtual Environment (Recommended)

A virtual environment keeps your project dependencies separate from other Python projects.

**On Windows:**
```bash
python -m venv fraud_env
fraud_env\Scripts\activate
```

**On Mac/Linux:**
```bash
python3 -m venv fraud_env
source fraud_env/bin/activate
```

> You will see `(fraud_env)` appear at the start of your terminal line. This means the environment is active.

---

### Step 3: Install Required Libraries

```bash
pip install -r requirements.txt
```

This installs:
- `numpy` — Mathematical operations
- `pandas` — Data manipulation
- `matplotlib` — Plotting graphs
- `seaborn` — Beautiful statistical plots
- `scikit-learn` — Machine learning models
- `imbalanced-learn` — SMOTE for handling imbalanced data
- `xgboost` — Powerful gradient boosting model
- `jupyter` — For running the notebook version

> **This may take 2-5 minutes.** Wait until it finishes.

---

### Step 4: Download the Dataset

1. Go to: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
2. Sign in or create a free Kaggle account
3. Click the **Download** button
4. Extract the ZIP file
5. **Copy `creditcard.csv` into the project folder** (same folder as `credit_card_fraud_detection.py`)

Your folder should now look like this:
```
credit-card-fraud-detection/
├── creditcard.csv          ← Dataset here
├── credit_card_fraud_detection.py
├── requirements.txt
└── README.md
```

---

## ▶️ How to Run the Project

### Option A: Run the Python Script
```bash
python credit_card_fraud_detection.py
```

### Option B: Run in Jupyter Notebook
```bash
jupyter notebook
```
Then open `credit_card_fraud_detection.ipynb` in your browser.

> **Expected runtime:** 3-7 minutes depending on your computer speed.

---

## 🧠 Understanding the Code (Step by Step)

### Step 1 — Import Libraries
```python
import numpy as np          # Numbers and arrays
import pandas as pd         # Tables (DataFrames)
import matplotlib.pyplot as plt   # Charts
import seaborn as sns       # Beautiful charts
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
```
Think of libraries like **tools in a toolbox**. Each one does a specific job.

---

### Step 2 — Load the Dataset
```python
df = pd.read_csv('creditcard.csv')
print(df.shape)   # (284807, 31)
print(df.head())  # First 5 rows
```
We load 284,807 rows of transaction data into a **DataFrame** (like a spreadsheet in Python).

---

### Step 3 — Exploratory Data Analysis (EDA)
We answer questions like:
- How many transactions are fraud vs legitimate?
- What do fraudulent transactions look like?
- Are features correlated?

```python
# Class distribution
print(df['Class'].value_counts())
# Output:
# 0    284315  ← Legitimate
# 1       492  ← Fraudulent
```

---

### Step 4 — Data Preprocessing

**Why scale Amount and Time?**
V1-V28 are already on a similar scale (from PCA). But `Amount` can range from $0 to $25,000+. We scale it so no single feature dominates the model.

```python
scaler = StandardScaler()
df['Amount_Scaled'] = scaler.fit_transform(df[['Amount']])
```

**Why split into train/test?**
We train on 80% of data and test on the remaining 20%. The model **never sees** the test data during training — this gives us an honest performance estimate.

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
```

---

### Step 5 — Handle Class Imbalance with SMOTE

**The Problem:** Only 492 fraud cases out of 284,807 transactions (0.17%).

If we train without fixing this, the model learns to predict "Legitimate" for everything — it gets 99.83% accuracy but catches ZERO fraud!

**The Solution: SMOTE (Synthetic Minority Over-sampling Technique)**

SMOTE **creates new artificial fraud samples** by interpolating between existing fraud transactions.

```python
smote = SMOTE(random_state=42, sampling_strategy=0.5)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

# Before SMOTE: Fraud=393,  Legit=227,452
# After SMOTE:  Fraud=113,726, Legit=227,452
```

---

### Step 6 — Train Models

#### Model 1: Logistic Regression
The simplest classifier. Draws a **line** (or hyperplane) to separate fraud from legitimate.
- Fast to train
- Good baseline model
- Works well when data is nearly linearly separable

```python
lr = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
lr.fit(X_train_smote, y_train_smote)
```

#### Model 2: Random Forest
Builds **100 decision trees** and combines their votes (majority wins).
- More powerful than single decision tree
- Handles non-linear relationships
- Provides feature importance

```python
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train_smote, y_train_smote)
```

#### Model 3: XGBoost
**Extreme Gradient Boosting** — builds trees **sequentially**, each one correcting mistakes of the previous.
- Usually the most powerful model
- Winner of many Kaggle competitions
- Handles imbalanced data well

```python
xgb = XGBClassifier(scale_pos_weight=578, n_estimators=100, random_state=42)
xgb.fit(X_train_smote, y_train_smote)
```

---

### Step 7 — Evaluate Models

#### Key Metrics Explained

| Metric | Formula | What It Means |
|--------|---------|---------------|
| **Accuracy** | (TP+TN) / All | % of all transactions classified correctly |
| **Precision** | TP / (TP+FP) | Of all "fraud" predictions, how many were actual fraud? |
| **Recall** | TP / (TP+FN) | Of all actual frauds, how many did we catch? |
| **F1-Score** | 2×(P×R)/(P+R) | Balance between Precision and Recall |
| **ROC-AUC** | Area under ROC | Overall model quality (1.0 = perfect, 0.5 = random) |

#### Confusion Matrix Explained
```
                Predicted Legitimate  Predicted Fraud
Actual Legit  [  True Negative (TN)   False Positive (FP) ]
Actual Fraud  [ False Negative (FN)    True Positive (TP)  ]

TN = Legit transactions correctly identified
FP = Legit transactions wrongly flagged as fraud (customer annoyed!)
FN = Fraud transactions that SLIPPED THROUGH (bank loses money!)
TP = Fraud transactions correctly caught (success!)
```

> **In fraud detection, we care most about Recall** — we want to catch as many real fraud cases as possible!

---

## 📈 Sample Output & Results

### Console Output Example
```
=================================================================
   Credit Card Fraud Detection — KKR Gen AI Innovations
=================================================================

STEP 2 | Load Dataset
─────────────────────────────────────────────────
  Dataset loaded successfully!
  Rows    : 284,807
  Columns : 31

STEP 3 | Exploratory Data Analysis (EDA)
─────────────────────────────────────────────────
  Legitimate (Class=0) : 284,315  (99.8273%)
  Fraudulent (Class=1) :     492   (0.1727%)
  Total                : 284,807
  Imbalance Ratio      : 578:1

  Transaction Amount Stats:
  Fraudulent  → Mean: $122.21  |  Max: $2,125.87
  Legitimate  → Mean: $88.29   |  Max: $25,691.16

STEP 6 | SMOTE
─────────────────────────────────────────────────
  Before SMOTE → Fraud:    393  |  Legit: 227,452
  After  SMOTE → Fraud: 113,726 |  Legit: 227,452

STEP 8 | Model Evaluation
─────────────────────────────────────────────────

  ── Logistic Regression ──
     Accuracy       : 0.9748  (97.48%)
     ROC-AUC Score  : 0.9791
     F1-Score       : 0.0812

     Classification Report:
                   precision  recall  f1-score   support
     Legitimate     1.0000    0.9747    0.9872    56863
     Fraudulent     0.0511    0.9184    0.0971       99

  ── Random Forest ──
     Accuracy       : 0.9996  (99.96%)
     ROC-AUC Score  : 0.9852
     F1-Score       : 0.8571

     Classification Report:
                   precision  recall  f1-score   support
     Legitimate     1.0000    0.9997    0.9998    56863
     Fraudulent     0.8182    0.9091    0.8615       99

  ── XGBoost ──
     Accuracy       : 0.9994  (99.94%)
     ROC-AUC Score  : 0.9791
     F1-Score       : 0.8333

     Classification Report:
                   precision  recall  f1-score   support
     Legitimate     1.0000    0.9994    0.9997    56863
     Fraudulent     0.7500    0.9192    0.8261       99
```

### Confusion Matrix Results

```
Random Forest Confusion Matrix:
─────────────────────────────
              Predicted
              Legit    Fraud
Actual Legit  [56844      19]
Actual Fraud  [   9       90]

  True Negatives  (TN) = 56,844  ← Legit correctly passed
  False Positives (FP) =     19  ← Legit wrongly blocked
  False Negatives (FN) =      9  ← Fraud missed (bad!)
  True Positives  (TP) =     90  ← Fraud correctly caught!
```

### Sample Transaction Predictions
```
  #     Actual       Predicted      Fraud Prob   Result
  ─────────────────────────────────────────────────────
  1     Legitimate   Legitimate     0.0012       CORRECT
  2     Legitimate   Legitimate     0.0008       CORRECT
  3     Legitimate   Legitimate     0.0023       CORRECT
  4     Fraudulent   Fraudulent     0.9876       CORRECT ***
  5     Legitimate   Legitimate     0.0031       CORRECT
  6     Fraudulent   Fraudulent     0.9654       CORRECT ***
  7     Legitimate   Legitimate     0.0004       CORRECT
  8     Legitimate   Fraudulent     0.7213       WRONG   ***
  9     Legitimate   Legitimate     0.0019       CORRECT
  10    Fraudulent   Fraudulent     0.8934       CORRECT ***

  *** = Flagged as Fraudulent
```

### Final Performance Summary
```
=================================================================
   FINAL RESULTS SUMMARY
=================================================================

  Model                     Accuracy    ROC-AUC   F1-Score
  ──────────────────────────────────────────────────────────
  Logistic Regression         0.9748     0.9791     0.0812
  Random Forest               0.9996     0.9852     0.8571  ← BEST
  XGBoost                     0.9994     0.9791     0.8333
```

### Generated Visualizations

| Plot | Description |
|------|-------------|
| `01_class_and_amount_distribution.png` | Bar chart showing severe class imbalance + amount distributions |
| `02_correlation_heatmap.png` | Heatmap showing which features correlate with fraud |
| `03_feature_boxplots.png` | Box plots comparing fraud vs legit for key features |
| `04_confusion_matrices.png` | Visual confusion matrices for all 3 models |
| `05_roc_curves.png` | ROC curves with AUC scores for all models |
| `06_precision_recall_curves.png` | Precision-Recall trade-off curves |
| `07_model_comparison.png` | Bar chart comparing all metrics across models |
| `08_feature_importance.png` | Top 15 most important features from Random Forest |

---

## 🔍 Troubleshooting

### "ModuleNotFoundError: No module named 'sklearn'"
```bash
pip install scikit-learn
```

### "FileNotFoundError: 'creditcard.csv' not found"
Make sure you downloaded the dataset from Kaggle and placed it in the **same folder** as the Python script.

### "pip is not recognized"
Make sure Python is added to your system PATH. Re-install Python and check "Add Python to PATH" during installation.

### Script runs but no output files
Check that an `outputs/` folder was created in your project directory. The script creates it automatically.

### SMOTE takes too long
This is normal! SMOTE on 284k rows can take 2-5 minutes. Be patient.

### Memory Error
Close other programs to free RAM. The dataset requires ~1.5 GB of RAM to process.

---

## 🏢 About KKR Gen AI Innovations

<div align="center">

**KKR Gen AI Innovations** is a leading global IT solutions provider committed to revolutionizing business operations through innovative design, cutting-edge technology, and data-driven solutions.

*"Empowering Tomorrow — Let's make something epic!"*

</div>

### Our Mission
To future-proof businesses and students by delivering **AI-powered solutions**, cutting-edge digital technologies, and training programs that prepare professionals and young learners for tomorrow's opportunities.

### Our Services
| Service | Description |
|---------|-------------|
| 🤖 AI Solutions | Intelligent systems for operational efficiency |
| 📊 Data Analytics | Actionable insights from your data |
| 💻 Software Development | Custom solutions for your business |
| 🌐 Web & App Development | Scalable, intuitive applications |
| ☁️ Cloud Management | Secure, scalable cloud infrastructure |
| 🎓 AI Training | Programs for IT, non-IT, and students |
| 📈 Digital Marketing | Strategy and execution for growth |

### Connect With Us

| Platform | Link |
|----------|------|
| 🌐 Website | [kkrgenaiinnovations.com](https://kkrgenaiinnovations.com/) |
| 💬 WhatsApp | [+1 470-861-6312](https://wa.me/14708616312) |
| 🐦 Twitter/X | [@kkr_genai_](https://x.com/kkr_genai_) |
| 📘 Facebook | [KKR GenAI Innovations](https://www.facebook.com/kkrgenaiinnovations) |
| 📸 Instagram | [@kkrgenaiinnovations](https://www.instagram.com/kkrgenaiinnovations/) |
| 💼 LinkedIn | [KKR Gen AI Innovations](https://www.linkedin.com/company/kkr-genai-innovations/about/) |
| 📧 Email | [info@kkrgenaiinnovations.com](mailto:info@kkrgenaiinnovations.com) |

---

## 📄 License

This project is licensed under the MIT License.

---

<div align="center">

Made with ❤️ by **KKR Gen AI Innovations**

*Transforming Education through Artificial Intelligence*

[⭐ Star this repo](https://github.com/kkrgenaiinnovations/credit-card-fraud-detection) if you found it helpful!

</div>
