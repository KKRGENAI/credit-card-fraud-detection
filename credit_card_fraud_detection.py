# =============================================================================
#  ██╗  ██╗██╗  ██╗██████╗      ██████╗ ███████╗███╗   ██╗ █████╗ ██╗
#  ██║ ██╔╝██║ ██╔╝██╔══██╗    ██╔════╝ ██╔════╝████╗  ██║██╔══██╗██║
#  █████╔╝ █████╔╝ ██████╔╝    ██║  ███╗█████╗  ██╔██╗ ██║███████║██║
#  ██╔═██╗ ██╔═██╗ ██╔══██╗    ██║   ██║██╔══╝  ██║╚██╗██║██╔══██║██║
#  ██║  ██╗██║  ██╗██║  ██║    ╚██████╔╝███████╗██║ ╚████║██║  ██║██║
#  ╚═╝  ╚═╝╚═╝  ╚═╝╚═╝  ╚═╝    ╚═════╝ ╚══════╝╚═╝  ╚═══╝╚═╝  ╚═╝╚═╝
# =============================================================================
#
#   Project  : Credit Card Fraud Detection using Machine Learning
#   Company  : KKR Gen AI Innovations
#   Website  : https://kkrgenaiinnovations.com/
#   WhatsApp : +1 470-861-6312
#   Email    : info@kkrgenaiinnovations.com
#
#   Social Media:
#   Twitter/X   : https://x.com/kkr_genai_
#   Facebook    : https://www.facebook.com/kkrgenaiinnovations
#   Instagram   : https://www.instagram.com/kkrgenaiinnovations/
#   LinkedIn    : https://www.linkedin.com/company/kkr-genai-innovations/about/
#
# =============================================================================

"""
Credit Card Fraud Detection - Complete Machine Learning Pipeline
================================================================
This project detects fraudulent credit card transactions using:
  - Data Exploration & Visualization
  - Handling Class Imbalance (SMOTE + Undersampling)
  - Logistic Regression, Random Forest, XGBoost
  - Evaluation: Confusion Matrix, ROC-AUC, Precision-Recall

Dataset: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
"""

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1: Import Libraries
# ─────────────────────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')           # non-interactive backend (works without display)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
import os

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_auc_score, roc_curve,
    precision_recall_curve, average_precision_score,
    accuracy_score, f1_score
)
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("[INFO] XGBoost not installed. Skipping XGBoost model.")

warnings.filterwarnings('ignore')
np.random.seed(42)

# Output directory for saved plots
os.makedirs("outputs", exist_ok=True)

BRAND = "\n[KKR Gen AI Innovations | https://kkrgenaiinnovations.com/]\n"

print("=" * 65)
print("   Credit Card Fraud Detection — KKR Gen AI Innovations")
print("=" * 65)
print(BRAND)

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2: Load Dataset
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "─" * 65)
print(" STEP 2 | Load Dataset")
print("─" * 65)

CSV_PATH = "creditcard.csv"

if not os.path.exists(CSV_PATH):
    print(f"""
[ERROR] Dataset not found: '{CSV_PATH}'

Please download it from Kaggle:
  https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Then place 'creditcard.csv' in the same folder as this script.
""")
    raise FileNotFoundError(f"'{CSV_PATH}' not found.")

df = pd.read_csv(CSV_PATH)

print(f"\n Dataset loaded successfully!")
print(f"  Rows    : {df.shape[0]:,}")
print(f"  Columns : {df.shape[1]}")
print(f"\nFirst 5 rows:\n")
print(df.head().to_string())

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3: Exploratory Data Analysis (EDA)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "─" * 65)
print(" STEP 3 | Exploratory Data Analysis (EDA)")
print("─" * 65)

# 3a. Basic Info
print("\n--- Dataset Info ---")
print(f"Columns  : {list(df.columns)}\n")
print("Data Types:")
print(df.dtypes.to_string())
print("\nMissing Values:")
print(df.isnull().sum().to_string())

# 3b. Class Distribution
fraud_count   = df['Class'].value_counts()[1]
legit_count   = df['Class'].value_counts()[0]
total         = len(df)
fraud_pct     = (fraud_count / total) * 100
legit_pct     = (legit_count / total) * 100

print("\n--- Class Distribution ---")
print(f"  Legitimate (Class=0) : {legit_count:,}  ({legit_pct:.4f}%)")
print(f"  Fraudulent (Class=1) : {fraud_count:,}   ({fraud_pct:.4f}%)")
print(f"  Total                : {total:,}")
print(f"\n  Imbalance Ratio      : {legit_count // fraud_count}:1  (Legitimate vs Fraud)")

# 3c. Statistical Summary
print("\n--- Statistical Summary ---")
print(df.describe().to_string())

# 3d. Transaction Amount by Class
fraud_amt = df[df['Class'] == 1]['Amount']
legit_amt = df[df['Class'] == 0]['Amount']
print("\n--- Transaction Amount Stats ---")
print(f"  Fraudulent  → Mean: ${fraud_amt.mean():.2f}  |  Max: ${fraud_amt.max():.2f}  |  Min: ${fraud_amt.min():.2f}")
print(f"  Legitimate  → Mean: ${legit_amt.mean():.2f}  |  Max: ${legit_amt.max():.2f}  |  Min: ${legit_amt.min():.2f}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 4: Data Visualization
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "─" * 65)
print(" STEP 4 | Data Visualization")
print("─" * 65)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Credit Card Fraud Detection — KKR Gen AI Innovations',
             fontsize=13, fontweight='bold', color='#1a1a2e')

# Plot 1: Class Distribution Bar
labels  = ['Legitimate (0)', 'Fraud (1)']
counts  = [legit_count, fraud_count]
colors  = ['#2196F3', '#F44336']
bars    = axes[0].bar(labels, counts, color=colors, edgecolor='white', width=0.5)
axes[0].set_title('Class Distribution', fontweight='bold')
axes[0].set_ylabel('Number of Transactions')
for bar, count in zip(bars, counts):
    axes[0].text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 1000,
                 f'{count:,}', ha='center', va='bottom', fontweight='bold')
axes[0].set_yscale('log')
axes[0].set_xlabel('Transaction Class')

# Plot 2: Transaction Amount Distribution
axes[1].hist(legit_amt.clip(upper=500), bins=60, alpha=0.6,
             color='#2196F3', label='Legitimate', edgecolor='white')
axes[1].hist(fraud_amt.clip(upper=500), bins=60, alpha=0.7,
             color='#F44336', label='Fraudulent', edgecolor='white')
axes[1].set_title('Transaction Amount Distribution (capped at $500)', fontweight='bold')
axes[1].set_xlabel('Amount ($)')
axes[1].set_ylabel('Frequency')
axes[1].legend()

plt.tight_layout()
plt.savefig('outputs/01_class_and_amount_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("  [Saved] outputs/01_class_and_amount_distribution.png")

# Plot 3: Correlation Heatmap (top features)
plt.figure(figsize=(14, 10))
top_features = ['V1','V2','V3','V4','V5','V6','V7','V8','V9','V10',
                'V11','V12','V14','V17','Amount','Class']
corr_matrix = df[top_features].corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f',
            cmap='RdYlBu_r', center=0, square=True,
            linewidths=0.5, cbar_kws={"shrink": 0.8},
            annot_kws={"size": 7})
plt.title('Feature Correlation Heatmap — KKR Gen AI Innovations',
          fontsize=13, fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig('outputs/02_correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("  [Saved] outputs/02_correlation_heatmap.png")

# Plot 4: Box Plots for key features
key_feats = ['V1', 'V3', 'V4', 'V9', 'V10', 'V11', 'V12', 'V14', 'V16', 'V17']
fig, axes = plt.subplots(2, 5, figsize=(18, 8))
axes = axes.flatten()
for i, feat in enumerate(key_feats):
    fraud_data = df[df['Class'] == 1][feat]
    legit_data = df[df['Class'] == 0][feat]
    axes[i].boxplot([legit_data, fraud_data],
                    labels=['Legit', 'Fraud'],
                    patch_artist=True,
                    boxprops=dict(facecolor='#2196F3', alpha=0.6),
                    medianprops=dict(color='red', linewidth=2))
    axes[i].set_title(feat, fontweight='bold')
    axes[i].set_xlabel('Class')
fig.suptitle('Feature Distributions: Legitimate vs Fraudulent — KKR Gen AI Innovations',
             fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig('outputs/03_feature_boxplots.png', dpi=150, bbox_inches='tight')
plt.close()
print("  [Saved] outputs/03_feature_boxplots.png")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 5: Data Preprocessing
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "─" * 65)
print(" STEP 5 | Data Preprocessing")
print("─" * 65)

# Scale Amount and Time (V1-V28 are already PCA-scaled)
scaler = StandardScaler()
df['Amount_Scaled'] = scaler.fit_transform(df[['Amount']])
df['Time_Scaled']   = scaler.fit_transform(df[['Time']])

# Drop original unscaled columns
df_processed = df.drop(['Time', 'Amount'], axis=1)

# Features and Target
X = df_processed.drop('Class', axis=1)
y = df_processed['Class']

print(f"\n  Features shape : {X.shape}")
print(f"  Target shape   : {y.shape}")
print(f"  Feature list   : {list(X.columns)}")

# Train-Test Split (stratified to preserve class ratio)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n  Training set   : {X_train.shape[0]:,} samples")
print(f"  Test set       : {X_test.shape[0]:,} samples")
print(f"  Train fraud %  : {y_train.mean() * 100:.4f}%")
print(f"  Test fraud %   : {y_test.mean() * 100:.4f}%")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 6: Handle Class Imbalance using SMOTE
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "─" * 65)
print(" STEP 6 | Handle Class Imbalance with SMOTE")
print("─" * 65)

print("\n  Technique: SMOTE (Synthetic Minority Over-sampling Technique)")
print("  SMOTE creates synthetic fraud samples to balance the dataset.")

# Apply SMOTE to training data only
smote = SMOTE(random_state=42, sampling_strategy=0.5)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

print(f"\n  Before SMOTE → Fraud: {y_train.sum():,}  |  Legit: {(y_train == 0).sum():,}")
print(f"  After  SMOTE → Fraud: {y_train_smote.sum():,}  |  Legit: {(y_train_smote == 0).sum():,}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 7: Model Training
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "─" * 65)
print(" STEP 7 | Model Training")
print("─" * 65)

models = {}

# ── 7a. Logistic Regression ──────────────────────────────────────────────────
print("\n  [1/3] Training Logistic Regression...")
lr = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
lr.fit(X_train_smote, y_train_smote)
models['Logistic Regression'] = lr
print("       Done.")

# ── 7b. Random Forest ────────────────────────────────────────────────────────
print("  [2/3] Training Random Forest (100 trees)...")
rf = RandomForestClassifier(n_estimators=100, class_weight='balanced',
                             random_state=42, n_jobs=-1)
rf.fit(X_train_smote, y_train_smote)
models['Random Forest'] = rf
print("       Done.")

# ── 7c. XGBoost ──────────────────────────────────────────────────────────────
if XGBOOST_AVAILABLE:
    print("  [3/3] Training XGBoost...")
    scale_pos = (y_train == 0).sum() / (y_train == 1).sum()
    xgb = XGBClassifier(scale_pos_weight=scale_pos, n_estimators=100,
                        random_state=42, eval_metric='logloss',
                        use_label_encoder=False)
    xgb.fit(X_train_smote, y_train_smote)
    models['XGBoost'] = xgb
    print("       Done.")
else:
    print("  [3/3] XGBoost skipped (not installed).")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 8: Model Evaluation
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "─" * 65)
print(" STEP 8 | Model Evaluation")
print("─" * 65)

results = {}

for name, model in models.items():
    y_pred      = model.predict(X_test)
    y_prob      = model.predict_proba(X_test)[:, 1]
    acc         = accuracy_score(y_test, y_pred)
    roc_auc     = roc_auc_score(y_test, y_prob)
    f1          = f1_score(y_test, y_pred)
    avg_prec    = average_precision_score(y_test, y_prob)
    results[name] = {
        'y_pred': y_pred, 'y_prob': y_prob,
        'Accuracy': acc, 'ROC-AUC': roc_auc,
        'F1-Score': f1, 'Avg Precision': avg_prec
    }

    print(f"\n  ── {name} ──")
    print(f"     Accuracy       : {acc:.4f}  ({acc*100:.2f}%)")
    print(f"     ROC-AUC Score  : {roc_auc:.4f}")
    print(f"     F1-Score       : {f1:.4f}")
    print(f"     Avg Precision  : {avg_prec:.4f}")
    print(f"\n     Classification Report:")
    print(classification_report(y_test, y_pred,
                                target_names=['Legitimate', 'Fraudulent'],
                                digits=4))
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    print(f"     Confusion Matrix:")
    print(f"       True Negative  (TN) = {tn:,}   ← Legit correctly identified")
    print(f"       False Positive (FP) = {fp:,}    ← Legit wrongly flagged as Fraud")
    print(f"       False Negative (FN) = {fn:,}    ← Fraud missed by model")
    print(f"       True Positive  (TP) = {tp:,}    ← Fraud correctly caught")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 9: Visualization of Results
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "─" * 65)
print(" STEP 9 | Saving Result Visualizations")
print("─" * 65)

model_colors = {
    'Logistic Regression': '#2196F3',
    'Random Forest':       '#4CAF50',
    'XGBoost':             '#FF9800'
}

# Plot 5: Confusion Matrices
n_models = len(models)
fig, axes = plt.subplots(1, n_models, figsize=(7 * n_models, 5))
if n_models == 1:
    axes = [axes]
fig.suptitle('Confusion Matrices — KKR Gen AI Innovations',
             fontsize=13, fontweight='bold')

for ax, (name, res) in zip(axes, results.items()):
    cm = confusion_matrix(y_test, res['y_pred'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Legit', 'Fraud'],
                yticklabels=['Legit', 'Fraud'],
                linewidths=1, cbar=False,
                annot_kws={"size": 14, "weight": "bold"})
    ax.set_title(name, fontweight='bold', fontsize=11)
    ax.set_xlabel('Predicted', fontsize=10)
    ax.set_ylabel('Actual', fontsize=10)
plt.tight_layout()
plt.savefig('outputs/04_confusion_matrices.png', dpi=150, bbox_inches='tight')
plt.close()
print("  [Saved] outputs/04_confusion_matrices.png")

# Plot 6: ROC Curves
plt.figure(figsize=(8, 6))
for name, res in results.items():
    fpr, tpr, _ = roc_curve(y_test, res['y_prob'])
    auc = res['ROC-AUC']
    color = model_colors.get(name, '#607D8B')
    plt.plot(fpr, tpr, label=f'{name}  (AUC = {auc:.4f})',
             color=color, lw=2.5)
plt.plot([0, 1], [0, 1], 'k--', lw=1.5, label='Random Classifier')
plt.fill_between([0, 1], [0, 1], alpha=0.05, color='gray')
plt.xlabel('False Positive Rate', fontsize=11)
plt.ylabel('True Positive Rate', fontsize=11)
plt.title('ROC-AUC Curves — KKR Gen AI Innovations', fontsize=13, fontweight='bold')
plt.legend(loc='lower right', fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('outputs/05_roc_curves.png', dpi=150, bbox_inches='tight')
plt.close()
print("  [Saved] outputs/05_roc_curves.png")

# Plot 7: Precision-Recall Curves
plt.figure(figsize=(8, 6))
for name, res in results.items():
    prec, rec, _ = precision_recall_curve(y_test, res['y_prob'])
    ap = res['Avg Precision']
    color = model_colors.get(name, '#607D8B')
    plt.plot(rec, prec, label=f'{name}  (AP = {ap:.4f})',
             color=color, lw=2.5)
plt.axhline(y=fraud_pct / 100, color='r', linestyle='--',
            label=f'Baseline ({fraud_pct:.3f}%)')
plt.xlabel('Recall', fontsize=11)
plt.ylabel('Precision', fontsize=11)
plt.title('Precision-Recall Curves — KKR Gen AI Innovations', fontsize=13, fontweight='bold')
plt.legend(loc='upper right', fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('outputs/06_precision_recall_curves.png', dpi=150, bbox_inches='tight')
plt.close()
print("  [Saved] outputs/06_precision_recall_curves.png")

# Plot 8: Model Comparison Bar Chart
metric_names = ['Accuracy', 'ROC-AUC', 'F1-Score', 'Avg Precision']
model_names  = list(results.keys())
x = np.arange(len(metric_names))
width = 0.8 / len(model_names)

fig, ax = plt.subplots(figsize=(12, 6))
for i, (name, res) in enumerate(results.items()):
    vals = [res[m] for m in metric_names]
    offset = (i - len(model_names) / 2 + 0.5) * width
    bars = ax.bar(x + offset, vals, width * 0.9,
                  label=name, color=model_colors.get(name, '#607D8B'),
                  edgecolor='white', alpha=0.9)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f'{val:.3f}', ha='center', va='bottom',
                fontsize=8, fontweight='bold')

ax.set_xticks(x)
ax.set_xticklabels(metric_names, fontsize=11)
ax.set_ylim(0, 1.12)
ax.set_ylabel('Score', fontsize=11)
ax.set_title('Model Performance Comparison — KKR Gen AI Innovations',
             fontsize=13, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('outputs/07_model_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("  [Saved] outputs/07_model_comparison.png")

# Plot 9: Feature Importance (Random Forest)
if 'Random Forest' in models:
    rf_model = models['Random Forest']
    importances = pd.Series(rf_model.feature_importances_, index=X.columns)
    top15 = importances.nlargest(15).sort_values()

    plt.figure(figsize=(10, 7))
    bars = plt.barh(top15.index, top15.values,
                    color=plt.cm.viridis(np.linspace(0.2, 0.9, 15)),
                    edgecolor='white')
    for bar, val in zip(bars, top15.values):
        plt.text(val + 0.0005, bar.get_y() + bar.get_height() / 2,
                 f'{val:.4f}', va='center', fontsize=8)
    plt.xlabel('Feature Importance Score', fontsize=11)
    plt.title('Top 15 Feature Importances (Random Forest)\n— KKR Gen AI Innovations',
              fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig('outputs/08_feature_importance.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  [Saved] outputs/08_feature_importance.png")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 10: Best Model Summary & Sample Predictions
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "─" * 65)
print(" STEP 10 | Best Model & Sample Predictions")
print("─" * 65)

# Identify best model by ROC-AUC
best_name  = max(results, key=lambda k: results[k]['ROC-AUC'])
best_model = models[best_name]
best_res   = results[best_name]

print(f"\n  Best Model : {best_name}")
print(f"  ROC-AUC    : {best_res['ROC-AUC']:.4f}")
print(f"  F1-Score   : {best_res['F1-Score']:.4f}")

# Sample Predictions
print("\n  Sample Predictions (first 10 test transactions):")
print("  " + "─" * 55)
print(f"  {'#':<5} {'Actual':<12} {'Predicted':<14} {'Fraud Prob':<12} {'Result'}")
print("  " + "─" * 55)

label_map = {0: 'Legitimate', 1: 'Fraudulent'}
for i in range(min(10, len(y_test))):
    actual    = y_test.iloc[i]
    predicted = best_res['y_pred'][i]
    prob      = best_res['y_prob'][i]
    status    = "CORRECT" if actual == predicted else "WRONG"
    flag      = " ***" if predicted == 1 else ""
    print(f"  {i+1:<5} {label_map[actual]:<12} {label_map[predicted]:<14} {prob:<12.4f} {status}{flag}")

print("  " + "─" * 55)
print("  *** = Flagged as Fraudulent")

# Final Summary
print("\n" + "=" * 65)
print("   FINAL RESULTS SUMMARY")
print("=" * 65)
print(f"\n  {'Model':<25} {'Accuracy':>10} {'ROC-AUC':>10} {'F1-Score':>10}")
print("  " + "─" * 58)
for name, res in results.items():
    marker = " ← BEST" if name == best_name else ""
    print(f"  {name:<25} {res['Accuracy']:>10.4f} {res['ROC-AUC']:>10.4f} {res['F1-Score']:>10.4f}{marker}")

print("\n  All plots saved to: outputs/ folder")
print("\n" + "=" * 65)
print("   Project by KKR Gen AI Innovations")
print("   Website  : https://kkrgenaiinnovations.com/")
print("   WhatsApp : +1 470-861-6312")
print("   Email    : info@kkrgenaiinnovations.com")
print("=" * 65)
print(BRAND)
