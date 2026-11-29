"""
Execution script for Task B1: Detecting Fraudulent Job Postings (EMSCAD)
Handles mixed modalities (structured + text), ColumnTransformer, class imbalance,
validation threshold tuning, and the mandatory 3-way ablation study.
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

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, precision_recall_curve,
    roc_curve, confusion_matrix
)

# Plot styling
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 10
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

TASK_DIR = "B1_Fake_Job_Postings"
DATA_PATH = os.path.join(TASK_DIR, "data", "fake_job_postings.csv")
FIG_DIR = os.path.join(TASK_DIR, "figures")
REPORT_FIG_DIR = os.path.join(TASK_DIR, "report", "figures")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(REPORT_FIG_DIR, exist_ok=True)

def main():
    print("--- [Task B1] Step 1: Loading Dataset & EDA ---")
    df = pd.read_csv(DATA_PATH)
    n_total = len(df)
    n_fraud = int(df['fraudulent'].sum())
    n_real = n_total - n_fraud
    print(f"Total Postings: {n_total}")
    print(f"Class Balance: Real = {n_real} ({n_real/n_total*100:.2f}%), Fraud = {n_fraud} ({n_fraud/n_total*100:.2f}%)")

    # Missing values percentage
    missing_pct = (df.isnull().sum() / n_total * 100).sort_values(ascending=False)
    print("\nMissing Values Percentage:")
    print(missing_pct.head(10))

    # Figure 1: Missing values per column
    fig, ax = plt.subplots(figsize=(8, 5))
    missing_pct[missing_pct > 0].plot(kind='bar', color='#2b5c8f', edgecolor='black', ax=ax)
    ax.set_ylabel('% Missing', fontweight='bold')
    ax.set_title('Task B1: Percentage of Missing Values per Attribute', fontweight='bold', pad=12)
    plt.xticks(rotation=45, ha='right', fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "missing_values.png"), dpi=300)
    fig.savefig(os.path.join(REPORT_FIG_DIR, "missing_values.png"), dpi=300)
    plt.close(fig)

    # Free text concatenation
    text_cols = ['title', 'company_profile', 'description', 'requirements', 'benefits']
    for col in text_cols:
        df[col] = df[col].fillna('')

    df['full_text'] = (df['title'] + " " + 
                       df['company_profile'] + " " + 
                       df['description'] + " " + 
                       df['requirements'] + " " + 
                       df['benefits']).str.strip()
    
    df['char_length'] = df['full_text'].apply(len)
    df['word_count'] = df['full_text'].apply(lambda x: len(x.split()))

    # Figure 2: Text Length Distribution per Class
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.kdeplot(df[df['fraudulent']==0]['char_length'], label='Legitimate (0)', color='#2b5c8f', lw=2.2, ax=ax, clip=(0, 10000))
    sns.kdeplot(df[df['fraudulent']==1]['char_length'], label='Fraudulent (1)', color='#d95f02', lw=2.2, ax=ax, clip=(0, 10000))
    ax.set_xlabel('Total Concatenated Text Length (Characters)', fontweight='bold')
    ax.set_ylabel('Density', fontweight='bold')
    ax.set_title('Text Length Distribution by Job Posting Class', fontweight='bold', pad=12)
    ax.legend(frameon=True)
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "text_length_distribution.png"), dpi=300)
    fig.savefig(os.path.join(REPORT_FIG_DIR, "text_length_distribution.png"), dpi=300)
    plt.close(fig)

    # Figure 3: Fraud Rates by has_company_logo and employment_type
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    logo_fraud = df.groupby('has_company_logo')['fraudulent'].mean() * 100
    bars1 = ax1.bar(['No Logo (0)', 'Has Logo (1)'], logo_fraud, color=['#d95f02', '#2b5c8f'], width=0.45, edgecolor='black')
    ax1.set_ylabel('Fraud Rate (%)', fontweight='bold')
    ax1.set_title('Fraud Rate by Company Logo Presence', fontweight='bold')
    for b in bars1:
        ax1.text(b.get_x() + b.get_width()/2.0, b.get_height() + 0.3, f"{b.get_height():.2f}%", ha='center', fontweight='bold')

    emp_fraud = df.groupby('employment_type')['fraudulent'].agg(['mean', 'count'])
    emp_fraud = emp_fraud[emp_fraud['count'] > 50]['mean'] * 100
    emp_fraud = emp_fraud.sort_values(ascending=False)
    bars2 = ax2.bar(emp_fraud.index, emp_fraud.values, color='#7570b3', width=0.5, edgecolor='black')
    ax2.set_ylabel('Fraud Rate (%)', fontweight='bold')
    ax2.set_title('Fraud Rate by Employment Type (>50 ads)', fontweight='bold')
    plt.setp(ax2.get_xticklabels(), rotation=30, ha='right', fontweight='bold')
    for b in bars2:
        ax2.text(b.get_x() + b.get_width()/2.0, b.get_height() + 0.2, f"{b.get_height():.2f}%", ha='center', fontweight='bold')

    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fraud_rates_eda.png"), dpi=300)
    fig.savefig(os.path.join(REPORT_FIG_DIR, "fraud_rates_eda.png"), dpi=300)
    plt.close(fig)

    print("--- [Task B1] Step 2: Structured & Text Feature Engineering ---")
    # Structured features:
    # 1. Binary flags
    # 2. Missingness indicators (strong signals: missing profile, salary, benefits)
    df['missing_profile'] = (df['company_profile'] == '').astype(int)
    df['missing_requirements'] = (df['requirements'] == '').astype(int)
    df['missing_benefits'] = (df['benefits'] == '').astype(int)
    df['missing_salary'] = df['salary_range'].isnull().astype(int)

    # Fill categorical
    cat_cols = ['employment_type', 'required_experience', 'required_education']
    for c in cat_cols:
        df[c] = df[c].fillna('Unspecified')

    # Binary and numeric structured features
    num_cols = ['telecommuting', 'has_company_logo', 'has_questions',
                'missing_profile', 'missing_requirements', 'missing_benefits', 'missing_salary',
                'char_length', 'word_count']

    y = df['fraudulent'].values

    print("--- [Task B1] Step 3: Stratified 70/15/15 Train/Validation/Test Split ---")
    # First split: 70% train, 30% temp
    X_train_df, X_temp_df, y_train, y_temp = train_test_split(
        df, y, test_size=0.30, stratify=y, random_state=RANDOM_SEED
    )
    # Second split: 15% val, 15% test
    X_val_df, X_test_df, y_val, y_test = train_test_split(
        X_temp_df, y_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_SEED
    )

    print(f"Train Set: {len(X_train_df)} samples (Fraud: {y_train.sum()}, {y_train.mean()*100:.2f}%)")
    print(f"Val Set:   {len(X_val_df)} samples (Fraud: {y_val.sum()}, {y_val.mean()*100:.2f}%)")
    print(f"Test Set:  {len(X_test_df)} samples (Fraud: {y_test.sum()}, {y_test.mean()*100:.2f}%)")

    print("--- [Task B1] Step 4: Feature Preprocessing Pipelines ---")
    # 1. Structured preprocessor
    structured_preprocessor = ColumnTransformer(transformers=[
        ('num', StandardScaler(), num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=True), cat_cols)
    ])

    # 2. Text preprocessor (TF-IDF uni- and bi-grams, max 10,000 features)
    text_vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=10000,
        min_df=3,
        sublinear_tf=True
    )

    # 3. Combined preprocessor
    combined_preprocessor = ColumnTransformer(transformers=[
        ('num', StandardScaler(), num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=True), cat_cols),
        ('text', TfidfVectorizer(ngram_range=(1, 2), max_features=10000, min_df=3, sublinear_tf=True), 'full_text')
    ])

    # Transform representations
    print("Fitting preprocessors on training split only...")
    X_tr_struct = structured_preprocessor.fit_transform(X_train_df)
    X_val_struct = structured_preprocessor.transform(X_val_df)
    X_te_struct = structured_preprocessor.transform(X_test_df)

    X_tr_text = text_vectorizer.fit_transform(X_train_df['full_text'])
    X_val_text = text_vectorizer.transform(X_val_df['full_text'])
    X_te_text = text_vectorizer.transform(X_test_df['full_text'])

    X_tr_comb = combined_preprocessor.fit_transform(X_train_df)
    X_val_comb = combined_preprocessor.transform(X_val_df)
    X_te_comb = combined_preprocessor.transform(X_test_df)

    print(f"Structured feature dimension: {X_tr_struct.shape[1]}")
    print(f"Text feature dimension:       {X_tr_text.shape[1]}")
    print(f"Combined feature dimension:   {X_tr_comb.shape[1]}")

    print("--- [Task B1] Step 5: Training Models on Combined Features ---")
    # Benchmark 3 models:
    # 1. Logistic Regression (class_weight='balanced')
    # 2. SGDClassifier (loss='log_loss', class_weight='balanced')
    # 3. Random Forest (class_weight='balanced')
    models = {
        'Logistic Regression': LogisticRegression(C=1.0, class_weight='balanced', max_iter=1000, random_state=RANDOM_SEED),
        'Linear SVM (SGD log-loss)': SGDClassifier(loss='log_loss', class_weight='balanced', alpha=1e-4, random_state=RANDOM_SEED),
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=15, class_weight='balanced', random_state=RANDOM_SEED, n_jobs=-1)
    }

    trained_models = {}
    optimal_thresholds = {}

    for name, clf in models.items():
        print(f"Training {name} on combined features...")
        clf.fit(X_tr_comb, y_train)
        trained_models[name] = clf

        # Choose optimal decision threshold on Validation Set to maximize Fraud F1
        val_probs = clf.predict_proba(X_val_comb)[:, 1]
        t_candidates = np.linspace(0.10, 0.90, 81)
        best_t = 0.50
        best_f1 = -1.0

        for t in t_candidates:
            v_pred = (val_probs >= t).astype(int)
            score = f1_score(y_val, v_pred, pos_label=1, zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_t = t

        optimal_thresholds[name] = best_t
        print(f"  Validation Optimal Threshold: {best_t:.2f} (Val F1: {best_f1:.4f})")

    print("\n--- [Task B1] Step 6: Test Set Evaluation for Combined Models ---")
    test_metrics = []
    pr_curves = {}
    roc_curves_b1 = {}
    cm_dict_b1 = {}

    for name, clf in trained_models.items():
        t = optimal_thresholds[name]
        test_probs = clf.predict_proba(X_te_comb)[:, 1]
        test_preds = (test_probs >= t).astype(int)

        acc = accuracy_score(y_test, test_preds)
        prec = precision_score(y_test, test_preds, pos_label=1, zero_division=0)
        rec = recall_score(y_test, test_preds, pos_label=1, zero_division=0)
        f1 = f1_score(y_test, test_preds, pos_label=1, zero_division=0)
        pr_auc = average_precision_score(y_test, test_probs)
        roc_auc = roc_auc_score(y_test, test_probs)

        cm = confusion_matrix(y_test, test_preds)
        cm_dict_b1[name] = cm

        precision_curve, recall_curve, _ = precision_recall_curve(y_test, test_probs)
        pr_curves[name] = (recall_curve, precision_curve, pr_auc)

        fpr, tpr, _ = roc_curve(y_test, test_probs)
        roc_curves_b1[name] = (fpr, tpr, roc_auc)

        test_metrics.append({
            'Model': name,
            'Threshold': round(t, 2),
            'Accuracy': round(acc, 4),
            'Precision (Fraud)': round(prec, 4),
            'Recall (Fraud)': round(rec, 4),
            'F1 (Fraud)': round(f1, 4),
            'PR-AUC': round(pr_auc, 4),
            'ROC-AUC': round(roc_auc, 4)
        })

    b1_res_df = pd.DataFrame(test_metrics)
    print(b1_res_df.to_string(index=False))
    b1_res_df.to_csv(os.path.join(TASK_DIR, "test_metrics_combined.csv"), index=False)

    # Figure 4: Precision-Recall Curves
    fig, ax = plt.subplots(figsize=(7, 6))
    colors_b1 = ['#1b9e77', '#d95f02', '#7570b3']
    for (name, (r_curve, p_curve, score)), c in zip(pr_curves.items(), colors_b1):
        ax.plot(r_curve, p_curve, color=c, lw=2.2, label=f"{name} (PR-AUC = {score:.4f})")
    ax.axhline(n_fraud/n_total, color='gray', linestyle='--', alpha=0.7, label=f"Random Chance (AP = {n_fraud/n_total:.4f})")
    ax.set_xlabel('Recall (Fraud Detection Rate)', fontweight='bold')
    ax.set_ylabel('Precision (Positive Predictive Value)', fontweight='bold')
    ax.set_title('Test Set Precision-Recall Curves (Combined Modalities)', fontweight='bold', pad=12)
    ax.legend(loc='lower left', frameon=True)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "precision_recall_curves.png"), dpi=300)
    fig.savefig(os.path.join(REPORT_FIG_DIR, "precision_recall_curves.png"), dpi=300)
    plt.close(fig)

    # Figure 5: Confusion Matrices
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for i, (name, cm) in enumerate(cm_dict_b1.items()):
        ax = axes[i]
        sns.heatmap(cm, annot=True, fmt='d', cmap='Reds', cbar=False, ax=ax,
                    xticklabels=['Real (0)', 'Fraud (1)'],
                    yticklabels=['Real (0)', 'Fraud (1)'])
        ax.set_xlabel('Predicted Label', fontweight='bold')
        ax.set_ylabel('True Label', fontweight='bold')
        ax.set_title(f"{name}\nFN={cm[1,0]}, FP={cm[0,1]}", fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "confusion_matrices.png"), dpi=300)
    fig.savefig(os.path.join(REPORT_FIG_DIR, "confusion_matrices.png"), dpi=300)
    plt.close(fig)

    print("\n--- [Task B1] Step 7: MANDATORY ABLATION STUDY ---")
    # Compare Best Model (Logistic Regression) on:
    # (i) Structured Features Only
    # (ii) Text Features Only
    # (iii) Combined Features
    best_m_name = 'Logistic Regression'
    print(f"Running 3-Way Ablation using {best_m_name}...")

    # (i) Structured Only
    clf_struct = LogisticRegression(C=1.0, class_weight='balanced', max_iter=1000, random_state=RANDOM_SEED)
    clf_struct.fit(X_tr_struct, y_train)
    val_p_struct = clf_struct.predict_proba(X_val_struct)[:, 1]
    t_cand = np.linspace(0.1, 0.9, 81)
    best_t_s = t_cand[np.argmax([f1_score(y_val, (val_p_struct >= t).astype(int), pos_label=1, zero_division=0) for t in t_cand])]
    te_p_struct = clf_struct.predict_proba(X_te_struct)[:, 1]
    te_pred_struct = (te_p_struct >= best_t_s).astype(int)

    # (ii) Text Only
    clf_text = LogisticRegression(C=1.0, class_weight='balanced', max_iter=1000, random_state=RANDOM_SEED)
    clf_text.fit(X_tr_text, y_train)
    val_p_text = clf_text.predict_proba(X_val_text)[:, 1]
    best_t_txt = t_cand[np.argmax([f1_score(y_val, (val_p_text >= t).astype(int), pos_label=1, zero_division=0) for t in t_cand])]
    te_p_text = clf_text.predict_proba(X_te_text)[:, 1]
    te_pred_text = (te_p_text >= best_t_txt).astype(int)

    # (iii) Combined
    clf_comb = trained_models[best_m_name]
    best_t_c = optimal_thresholds[best_m_name]
    te_p_comb = clf_comb.predict_proba(X_te_comb)[:, 1]
    te_pred_comb = (te_p_comb >= best_t_c).astype(int)

    ablation_records = [
        {
            'Modality Setting': 'Structured Features Only',
            'Input Dimensions': X_tr_struct.shape[1],
            'Threshold': round(best_t_s, 2),
            'Accuracy': round(accuracy_score(y_test, te_pred_struct), 4),
            'Precision (Fraud)': round(precision_score(y_test, te_pred_struct, pos_label=1, zero_division=0), 4),
            'Recall (Fraud)': round(recall_score(y_test, te_pred_struct, pos_label=1, zero_division=0), 4),
            'F1-Score (Fraud)': round(f1_score(y_test, te_pred_struct, pos_label=1, zero_division=0), 4),
            'PR-AUC': round(average_precision_score(y_test, te_p_struct), 4),
            'ROC-AUC': round(roc_auc_score(y_test, te_p_struct), 4)
        },
        {
            'Modality Setting': 'Text Features Only (TF-IDF)',
            'Input Dimensions': X_tr_text.shape[1],
            'Threshold': round(best_t_txt, 2),
            'Accuracy': round(accuracy_score(y_test, te_pred_text), 4),
            'Precision (Fraud)': round(precision_score(y_test, te_pred_text, pos_label=1, zero_division=0), 4),
            'Recall (Fraud)': round(recall_score(y_test, te_pred_text, pos_label=1, zero_division=0), 4),
            'F1-Score (Fraud)': round(f1_score(y_test, te_pred_text, pos_label=1, zero_division=0), 4),
            'PR-AUC': round(average_precision_score(y_test, te_p_text), 4),
            'ROC-AUC': round(roc_auc_score(y_test, te_p_text), 4)
        },
        {
            'Modality Setting': 'Combined (Structured + Text)',
            'Input Dimensions': X_tr_comb.shape[1],
            'Threshold': round(best_t_c, 2),
            'Accuracy': round(accuracy_score(y_test, te_pred_comb), 4),
            'Precision (Fraud)': round(precision_score(y_test, te_pred_comb, pos_label=1, zero_division=0), 4),
            'Recall (Fraud)': round(recall_score(y_test, te_pred_comb, pos_label=1, zero_division=0), 4),
            'F1-Score (Fraud)': round(f1_score(y_test, te_pred_comb, pos_label=1, zero_division=0), 4),
            'PR-AUC': round(average_precision_score(y_test, te_p_comb), 4),
            'ROC-AUC': round(roc_auc_score(y_test, te_p_comb), 4)
        }
    ]

    ab_df_b1 = pd.DataFrame(ablation_records)
    print("\n=== B1 Mandatory Ablation Results (Test Set N=2682) ===")
    print(ab_df_b1.to_string(index=False))
    ab_df_b1.to_csv(os.path.join(TASK_DIR, "ablation_study_b1.csv"), index=False)

    # Figure 6: Ablation Comparison Bar Chart
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    metrics_plot = ['Precision (Fraud)', 'Recall (Fraud)', 'F1-Score (Fraud)', 'PR-AUC']
    x_pos = np.arange(len(metrics_plot))
    w = 0.25

    ax.bar(x_pos - w, [ablation_records[0][m] for m in metrics_plot], width=w, label='Structured Only', color='#7570b3', edgecolor='black')
    ax.bar(x_pos,     [ablation_records[1][m] for m in metrics_plot], width=w, label='Text Only', color='#d95f02', edgecolor='black')
    ax.bar(x_pos + w, [ablation_records[2][m] for m in metrics_plot], width=w, label='Combined (Both)', color='#1b9e77', edgecolor='black')

    ax.set_xticks(x_pos)
    ax.set_xticklabels(metrics_plot, fontweight='bold')
    ax.set_ylabel('Score', fontweight='bold')
    ax.set_title('Task B1 Ablation Study: Modality Performance Comparison', fontweight='bold', pad=12)
    ax.legend(frameon=True)
    ax.set_ylim(0, 1.05)
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "ablation_comparison.png"), dpi=300)
    fig.savefig(os.path.join(REPORT_FIG_DIR, "ablation_comparison.png"), dpi=300)
    plt.close(fig)

    print("\n--- [Task B1] Step 8: Top Fraud Indicators & Error Analysis ---")
    # Extract feature names from combined transformer
    feature_names = []
    # 1. num_cols
    feature_names.extend(num_cols)
    # 2. cat_cols one-hot
    cat_encoder = combined_preprocessor.named_transformers_['cat']
    feature_names.extend(cat_encoder.get_feature_names_out(cat_cols))
    # 3. text
    text_tf = combined_preprocessor.named_transformers_['text']
    feature_names.extend(text_tf.get_feature_names_out())

    feature_names = np.array(feature_names)
    comb_coef = clf_comb.coef_[0]

    # Top fraud words (positive coefficients)
    top_fraud_idx = np.argsort(comb_coef)[::-1][:15]
    top_fraud_features = feature_names[top_fraud_idx]
    top_fraud_weights = comb_coef[top_fraud_idx]

    # Top legitimate words (negative coefficients)
    top_real_idx = np.argsort(comb_coef)[:15]
    top_real_features = feature_names[top_real_idx]
    top_real_weights = comb_coef[top_real_idx]

    print("\nTop 15 Features Indicative of Fraud:")
    for f, w in zip(top_fraud_features, top_fraud_weights):
        print(f"  {f}: {w:+.4f}")

    # Figure 7: Top Fraud and Genuine Predictive Features
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    y_pos = np.arange(10)
    ax1.barh(y_pos, top_fraud_weights[:10][::-1], color='#d95f02', edgecolor='black')
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([str(f).replace('cat__', '').replace('text__', '') for f in top_fraud_features[:10]][::-1], fontweight='bold')
    ax1.set_xlabel('Logistic Regression Weight (Fraud Indicator)', fontweight='bold')
    ax1.set_title('Top 10 Fraud-Predictive Features', fontweight='bold')

    ax2.barh(y_pos, np.abs(top_real_weights[:10][::-1]), color='#2b5c8f', edgecolor='black')
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([str(f).replace('cat__', '').replace('text__', '') for f in top_real_features[:10]][::-1], fontweight='bold')
    ax2.set_xlabel('|Logistic Regression Weight| (Real Indicator)', fontweight='bold')
    ax2.set_title('Top 10 Genuine-Predictive Features', fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "top_indicative_features.png"), dpi=300)
    fig.savefig(os.path.join(REPORT_FIG_DIR, "top_indicative_features.png"), dpi=300)
    plt.close(fig)

    # Identify false positives (Legitimate classified as Fraud)
    X_test_df = X_test_df.copy()
    X_test_df['y_true'] = y_test
    X_test_df['y_pred'] = te_pred_comb
    X_test_df['prob_fraud'] = te_p_comb

    fp_samples = X_test_df[(X_test_df['y_true']==0) & (X_test_df['y_pred']==1)].sort_values('prob_fraud', ascending=False)
    print(f"\nTotal False Positives in Test Set: {len(fp_samples)}")
    fp_examples = []
    for _, row in fp_samples.head(3).iterrows():
        ex = {
            'job_id': int(row['job_id']),
            'title': str(row['title']),
            'has_company_logo': int(row['has_company_logo']),
            'prob_fraud': float(row['prob_fraud']),
            'excerpt': str(row['description'])[:200] + '...'
        }
        fp_examples.append(ex)
        print(f"\n[FP Job #{ex['job_id']}] Title: {ex['title']} | Prob Fraud: {ex['prob_fraud']:.3f} | Logo: {ex['has_company_logo']}")
        print(f"  Snippet: {ex['excerpt']}")

    # Save summary dictionary
    b1_summary = {
        'task': 'B1_Fake_Job_Postings',
        'samples_total': n_total,
        'fraud_total': n_fraud,
        'real_total': n_real,
        'fraud_pct': round(n_fraud/n_total*100, 2),
        'dummy_real_accuracy': round(n_real/n_total*100, 2),
        'train_samples': len(X_train_df),
        'val_samples': len(X_val_df),
        'test_samples': len(X_test_df),
        'models_evaluated': test_metrics,
        'ablation_study': ablation_records,
        'false_positive_examples': fp_examples
    }

    with open(os.path.join(TASK_DIR, "task_b1_summary.json"), "w") as f:
        json.dump(b1_summary, f, indent=2)

    print("\nTask B1 execution script finished successfully!")

if __name__ == '__main__':
    main()
