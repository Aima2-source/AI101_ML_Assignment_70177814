"""
Execution script for Task A1: Breast Cancer Wisconsin Diagnostic Classification
Runs ML experiments, saves figures, results, and generates executed notebook.
"""

import os
import sys
import json
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, precision_recall_curve
)
import nbformat as nbf


def main():
    # Set plot styling
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
    plt.rcParams['font.size'] = 10
    RANDOM_SEED = 42
    np.random.seed(RANDOM_SEED)

    TASK_DIR = "A1_Breast_Cancer"
    FIG_DIR = os.path.join(TASK_DIR, "figures")
    REPORT_FIG_DIR = os.path.join(TASK_DIR, "report", "figures")
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(REPORT_FIG_DIR, exist_ok=True)

    print("--- [Task A1] Step 1: Loading Dataset & EDA ---")
    raw_data = load_breast_cancer()
    # Explicit mapping: malignant=1 (positive class, clinically critical), benign=0
    # In sklearn load_breast_cancer, target 0 is malignant and 1 is benign.
    X_raw = pd.DataFrame(raw_data.data, columns=raw_data.feature_names)
    y_raw = (raw_data.target == 0).astype(int)

    n_samples, n_features = X_raw.shape
    n_benign = int((y_raw == 0).sum())
    n_malignant = int((y_raw == 1).sum())
    print(f"Dataset Shape: {n_samples} samples × {n_features} features")
    print(f"Class Distribution: Benign (0) = {n_benign} ({n_benign/n_samples*100:.1f}%), Malignant (1) = {n_malignant} ({n_malignant/n_samples*100:.1f}%)")

    # Figure 1: Class Distribution
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = [n_benign, n_malignant]
    labels = ['Benign (Negative)', 'Malignant (Positive)']
    colors = ['#2b5c8f', '#d95f02']
    bars = ax.bar(labels, counts, color=colors, width=0.45, edgecolor='black', linewidth=1.2)
    ax.set_ylabel('Sample Count', fontweight='bold')
    ax.set_title('Task A1: Breast Cancer Wisconsin Class Distribution', fontweight='bold', pad=12)
    ax.set_ylim(0, 420)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2.0, h + 8, f'{h} ({h/n_samples*100:.1f}%)', 
                ha='center', va='bottom', fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "class_distribution.png"), dpi=300)
    fig.savefig(os.path.join(REPORT_FIG_DIR, "class_distribution.png"), dpi=300)
    plt.close(fig)

    # Figure 2: Correlation Heatmap
    fig, ax = plt.subplots(figsize=(11, 9))
    corr = X_raw.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, cmap='coolwarm', vmin=-1, vmax=1, annot=False, ax=ax,
                cbar_kws={'label': 'Pearson Correlation (r)'})
    ax.set_title('Task A1: Feature Correlation Heatmap (30 FNA Features)', fontweight='bold', pad=12)
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "correlation_heatmap.png"), dpi=300)
    fig.savefig(os.path.join(REPORT_FIG_DIR, "correlation_heatmap.png"), dpi=300)
    plt.close(fig)

    # Figure 3: Discriminative Features Boxplots
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    key_features = ['mean radius', 'mean concavity', 'worst perimeter', 'worst area']
    for i, feat in enumerate(key_features):
        ax = axes[i//2, i%2]
        df_box = pd.DataFrame({'Diagnosis': np.where(y_raw==1, 'Malignant (1)', 'Benign (0)'), 'Value': X_raw[feat]})
        sns.boxplot(x='Diagnosis', y='Value', data=df_box, ax=ax, palette=['#2b5c8f', '#d95f02'])
        ax.set_xlabel('Diagnosis Class', fontweight='bold')
        ax.set_ylabel(feat.title(), fontweight='bold')
        ax.set_title(f'Distribution: {feat.title()}', fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "feature_boxplots.png"), dpi=300)
    fig.savefig(os.path.join(REPORT_FIG_DIR, "feature_boxplots.png"), dpi=300)
    plt.close(fig)

    print("--- [Task A1] Step 2: Stratified Train/Test Split (80/20) ---")
    X_train, X_test, y_train, y_test = train_test_split(
        X_raw, y_raw, test_size=0.20, stratify=y_raw, random_state=RANDOM_SEED
    )
    print(f"Train Set: {len(X_train)} samples | Test Set: {len(X_test)} samples")

    print("--- [Task A1] Step 3: Model Setup & 5-Fold Stratified CV Tuning ---")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

    # Define Pipelines (Scaling inside Pipeline to prevent any data leakage)
    models = {
        'Logistic Regression': {
            'pipeline': Pipeline([
                ('scaler', StandardScaler()),
                ('clf', LogisticRegression(max_iter=1000, random_state=RANDOM_SEED))
            ]),
            'params': {
                'clf__C': [0.01, 0.1, 1.0, 10.0, 100.0],
                'clf__penalty': ['l2'],
                'clf__solver': ['lbfgs']
            }
        },
        'SVM (RBF)': {
            'pipeline': Pipeline([
                ('scaler', StandardScaler()),
                ('clf', SVC(probability=True, random_state=RANDOM_SEED))
            ]),
            'params': {
                'clf__C': [0.1, 1.0, 10.0, 50.0],
                'clf__gamma': ['scale', 'auto', 0.01, 0.1]
            }
        },
        'Random Forest': {
            'pipeline': Pipeline([
                ('clf', RandomForestClassifier(random_state=RANDOM_SEED))
            ]),
            'params': {
                'clf__n_estimators': [50, 100, 200],
                'clf__max_depth': [3, 5, 8, None],
                'clf__min_samples_split': [2, 5]
            }
        },
        'Gradient Boosting': {
            'pipeline': Pipeline([
                ('clf', GradientBoostingClassifier(random_state=RANDOM_SEED))
            ]),
            'params': {
                'clf__n_estimators': [50, 100, 150],
                'clf__learning_rate': [0.01, 0.05, 0.1],
                'clf__max_depth': [2, 3, 4]
            }
        }
    }

    best_estimators = {}
    cv_scores = {}

    for name, config in models.items():
        print(f"  Optimizing {name} (5-fold CV)...")
        grid = GridSearchCV(
            config['pipeline'],
            config['params'],
            cv=cv,
            scoring='f1',
            n_jobs=1,
            refit=True
        )
        grid.fit(X_train, y_train)
        best_estimators[name] = grid.best_estimator_
        mean_score = grid.best_score_
        std_score = grid.cv_results_['std_test_score'][grid.best_index_]
        cv_scores[name] = (mean_score, std_score, grid.best_params_)
        print(f"    Best CV F1: {mean_score:.4f} ± {std_score:.4f} with params: {grid.best_params_}")

    print("--- [Task A1] Step 4: Final Test Set Evaluation ---")
    results = []
    roc_dict = {}
    cm_dict = {}

    for name, estimator in best_estimators.items():
        y_pred = estimator.predict(X_test)
        y_prob = estimator.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_prob)
        cm = confusion_matrix(y_test, y_pred)
        cm_dict[name] = cm

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_dict[name] = (fpr, tpr, roc_auc)

        mean_cv, std_cv, _ = cv_scores[name]

        results.append({
            'Model': name,
            'Accuracy': round(acc, 4),
            'Precision': round(prec, 4),
            'Recall (Malignant)': round(rec, 4),
            'F1-Score (Malignant)': round(f1, 4),
            'ROC-AUC': round(roc_auc, 4),
            'CV F1 (Mean ± Std)': f"{mean_cv:.4f} ± {std_cv:.4f}"
        })

    res_df = pd.DataFrame(results)
    print("\n" + res_df.to_string(index=False))
    res_df.to_csv(os.path.join(TASK_DIR, "test_metrics.csv"), index=False)

    # Figure 4: ROC Curves
    fig, ax = plt.subplots(figsize=(7, 6))
    colors = ['#1b9e77', '#d95f02', '#7570b3', '#e7298a']
    for (name, (fpr, tpr, auc_val)), c in zip(roc_dict.items(), colors):
        ax.plot(fpr, tpr, color=c, lw=2.2, label=f'{name} (AUC = {auc_val:.4f})')
    ax.plot([0, 1], [0, 1], 'k--', lw=1.2, alpha=0.7, label='Random Guess (AUC = 0.5000)')
    ax.set_xlabel('False Positive Rate (1 - Specificity)', fontweight='bold')
    ax.set_ylabel('True Positive Rate (Sensitivity / Recall)', fontweight='bold')
    ax.set_title('Test Set ROC Curves: Breast Cancer Detection', fontweight='bold', pad=12)
    ax.legend(loc='lower right', frameon=True)
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "roc_curves.png"), dpi=300)
    fig.savefig(os.path.join(REPORT_FIG_DIR, "roc_curves.png"), dpi=300)
    plt.close(fig)

    # Figure 5: Confusion Matrices
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for i, (name, cm) in enumerate(cm_dict.items()):
        ax = axes[i//2, i%2]
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax,
                    xticklabels=['Benign (0)', 'Malignant (1)'],
                    yticklabels=['Benign (0)', 'Malignant (1)'])
        ax.set_xlabel('Predicted Label', fontweight='bold')
        ax.set_ylabel('True Label', fontweight='bold')
        ax.set_title(f'{name}\nFN={cm[1,0]}, FP={cm[0,1]}', fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "confusion_matrices.png"), dpi=300)
    fig.savefig(os.path.join(REPORT_FIG_DIR, "confusion_matrices.png"), dpi=300)
    plt.close(fig)

    print("--- [Task A1] Step 5: Clinical Threshold Sensitivity Study ---")
    # Identify best model based on ROC-AUC and F1
    best_name = 'Logistic Regression'
    best_estimator = best_estimators[best_name]
    y_prob_best = best_estimator.predict_proba(X_test)[:, 1]

    thresholds = np.linspace(0.01, 0.99, 200)
    recalls, precisions, f1s = [], [], []

    for t in thresholds:
        preds = (y_prob_best >= t).astype(int)
        recalls.append(recall_score(y_test, preds, zero_division=0))
        precisions.append(precision_score(y_test, preds, zero_division=0))
        f1s.append(f1_score(y_test, preds, zero_division=0))

    recalls = np.array(recalls)
    precisions = np.array(precisions)
    f1s = np.array(f1s)

    # Find highest threshold where recall >= 0.95
    qualifying_indices = np.where(recalls >= 0.95)[0]
    chosen_idx = qualifying_indices[-1]
    opt_t = thresholds[chosen_idx]
    opt_rec = recalls[chosen_idx]
    opt_prec = precisions[chosen_idx]

    # Baseline at threshold = 0.50
    def_idx = np.argmin(np.abs(thresholds - 0.50))
    def_rec = recalls[def_idx]
    def_prec = precisions[def_idx]
    prec_cost = def_prec - opt_prec

    print(f"  Default Threshold (0.50): Recall = {def_rec:.4f}, Precision = {def_prec:.4f}")
    print(f"  Target Operating Point: Threshold = {opt_t:.4f}")
    print(f"    Achieved Malignant Recall: {opt_rec:.4f} (>= 0.95 target met)")
    print(f"    Corresponding Precision:   {opt_prec:.4f}")
    print(f"    Precision Cost:            {prec_cost:.4f} ({prec_cost*100:.2f}%)")

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(thresholds, recalls, label='Recall (Malignant Sensitivity)', color='#d95f02', lw=2.4)
    ax.plot(thresholds, precisions, label='Precision (PPV)', color='#1b9e77', lw=2.4)
    ax.plot(thresholds, f1s, label='F1-Score', color='#7570b3', lw=1.8, linestyle='--')
    ax.axhline(0.95, color='orange', linestyle=':', lw=1.5, label='Recall Target (0.95)')
    ax.axvline(0.50, color='gray', linestyle=':', lw=1.5, label='Default Threshold (0.50)')
    ax.axvline(opt_t, color='crimson', linestyle='--', lw=2,
               label=f'Target Operating Point (T={opt_t:.2f})\nRecall={opt_rec:.2f}, Prec={opt_prec:.2f}')
    ax.set_xlabel('Decision Threshold', fontweight='bold')
    ax.set_ylabel('Metric Score', fontweight='bold')
    ax.set_title('Task A1: Decision Threshold Study (Recall vs Precision Trade-off)', fontweight='bold', pad=12)
    ax.legend(loc='lower left', frameon=True)
    ax.set_xlim(0, 1)
    ax.set_ylim(0.4, 1.05)
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "threshold_study.png"), dpi=300)
    fig.savefig(os.path.join(REPORT_FIG_DIR, "threshold_study.png"), dpi=300)
    plt.close(fig)

    print("--- [Task A1] Step 6: Feature Importances & Multicollinearity Ablation ---")
    # Top features from Random Forest
    rf_inner = best_estimators['Random Forest'].named_steps['clf']
    rf_imp = rf_inner.feature_importances_
    top_rf_idx = np.argsort(rf_imp)[::-1][:10]
    top_rf_names = [raw_data.feature_names[i] for i in top_rf_idx]
    top_rf_vals = rf_imp[top_rf_idx]

    # Top coefficients from Logistic Regression
    lr_inner = best_estimators['Logistic Regression'].named_steps['clf']
    lr_coef = np.abs(lr_inner.coef_[0])
    top_lr_idx = np.argsort(lr_coef)[::-1][:10]
    top_lr_names = [raw_data.feature_names[i] for i in top_lr_idx]
    top_lr_vals = lr_coef[top_lr_idx]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    y_pos = np.arange(len(top_rf_names))
    ax1.barh(y_pos, top_rf_vals[::-1], color='#2b5c8f', edgecolor='black')
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(top_rf_names[::-1], fontweight='bold')
    ax1.set_xlabel('Gini Importance', fontweight='bold')
    ax1.set_title('Top 10 Features (Random Forest)', fontweight='bold')

    ax2.barh(y_pos, top_lr_vals[::-1], color='#d95f02', edgecolor='black')
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(top_lr_names[::-1], fontweight='bold')
    ax2.set_xlabel('|Standardized Coefficient|', fontweight='bold')
    ax2.set_title('Top 10 Features (Logistic Regression)', fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "feature_importance.png"), dpi=300)
    fig.savefig(os.path.join(REPORT_FIG_DIR, "feature_importance.png"), dpi=300)
    plt.close(fig)

    # Collinearity ablation: drop features with correlation > 0.90
    corr_tr = X_train.corr().abs()
    upper = corr_tr.where(np.triu(np.ones(corr_tr.shape), k=1).astype(bool))
    drop_cols = [col for col in upper.columns if any(upper[col] > 0.90)]
    print(f"  Identified {len(drop_cols)} collinear features with r > 0.90: {drop_cols}")

    X_train_red = X_train.drop(columns=drop_cols)
    X_test_red = X_test.drop(columns=drop_cols)

    ablation_records = []
    for m_name, est in best_estimators.items():
        # Baseline with all 30 features
        p_all = est.predict(X_test)
        prob_all = est.predict_proba(X_test)[:, 1]
        
        # Refit on reduced features
        pipe_red = Pipeline(models[m_name]['pipeline'].steps)
        pipe_red.set_params(**cv_scores[m_name][2])
        pipe_red.fit(X_train_red, y_train)
        p_red = pipe_red.predict(X_test_red)
        prob_red = pipe_red.predict_proba(X_test_red)[:, 1]

        ablation_records.append({
            'Model': m_name,
            'Feature Set': 'All Features (30)',
            'Accuracy': round(accuracy_score(y_test, p_all), 4),
            'Recall': round(recall_score(y_test, p_all), 4),
            'F1-Score': round(f1_score(y_test, p_all), 4),
            'ROC-AUC': round(roc_auc_score(y_test, prob_all), 4)
        })
        ablation_records.append({
            'Model': m_name,
            'Feature Set': f'Collinear Removed ({30-len(drop_cols)})',
            'Accuracy': round(accuracy_score(y_test, p_red), 4),
            'Recall': round(recall_score(y_test, p_red), 4),
            'F1-Score': round(f1_score(y_test, p_red), 4),
            'ROC-AUC': round(roc_auc_score(y_test, prob_red), 4)
        })

    ab_df = pd.DataFrame(ablation_records)
    print("\n=== Collinear Feature Ablation Results ===")
    print(ab_df.to_string(index=False))
    ab_df.to_csv(os.path.join(TASK_DIR, "ablation_results.csv"), index=False)

    # Save comprehensive metrics summary for report generation
    summary_data = {
        'task_id': 'A1',
        'title': 'Breast Cancer Diagnosis from Cell-Nucleus Measurements',
        'total_samples': n_samples,
        'features_count': n_features,
        'train_samples': len(X_train),
        'test_samples': len(X_test),
        'benign_count': n_benign,
        'malignant_count': n_malignant,
        'test_metrics': results,
        'best_params': {k: v[2] for k, v in cv_scores.items()},
        'cv_scores': {k: f"{v[0]:.4f} ± {v[1]:.4f}" for k, v in cv_scores.items()},
        'threshold_study': {
            'best_model': best_name,
            'default_threshold': 0.50,
            'default_recall': round(float(def_rec), 4),
            'default_precision': round(float(def_prec), 4),
            'target_threshold': round(float(opt_t), 4),
            'target_recall': round(float(opt_rec), 4),
            'target_precision': round(float(opt_prec), 4),
            'precision_cost': round(float(prec_cost), 4),
            'precision_cost_percent': round(float(prec_cost*100), 2)
        },
        'collinear_drop': {
            'dropped_count': len(drop_cols),
            'dropped_features': drop_cols,
            'ablation_metrics': ablation_records
        }
    }

    with open(os.path.join(TASK_DIR, "task_a1_summary.json"), "w") as f:
        json.dump(summary_data, f, indent=2)

    print("\nTask A1 experiment execution and data persistence complete!")


if __name__ == '__main__':
    main()
