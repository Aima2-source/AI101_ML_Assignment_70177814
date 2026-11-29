"""
Generates the IEEE Conference LaTeX source and 2-page double-column PDF for Task A1.
"""

import os
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import inch, cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether, PageBreak
)
from reportlab.pdfgen import canvas

TASK_DIR = "A1_Breast_Cancer"
REPORT_DIR = os.path.join(TASK_DIR, "report")
SOURCE_DIR = os.path.join(REPORT_DIR, "source")
FIG_DIR = os.path.join(REPORT_DIR, "figures")
os.makedirs(SOURCE_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

# 1. Generate LaTeX source file (Report_Template_Two_Column.tex format)
latex_content = r"""\documentclass[conference,10pt,a4paper]{IEEEtran}
\usepackage{cite}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{algorithmic}
\usepackage{graphicx}
\usepackage{textcomp}
\usepackage{xcolor}
\usepackage{booktabs}
\usepackage{hyperref}

\hypersetup{
    colorlinks=true,
    linkcolor=blue,
    filecolor=magenta,      
    urlcolor=cyan,
}

\begin{document}

\title{Task A1: Breast Cancer Diagnosis from Cell-Nucleus Measurements\\
\large Machine Learning on Three Data Modalities --- Pool A: Numerical Modality}

\author{\IEEEauthorblockN{Aima Imran}
\IEEEauthorblockA{\textit{Department of Intelligent Systems} \\
\textit{The University of Lahore}\\
Lahore, Pakistan \\
Roll No: 70177814 \\
GitHub: \url{https://github.com/Aima2-source/ai101-ml-assignment-70177814}}
}

\maketitle

\begin{abstract}
Early and accurate diagnosis of breast carcinoma from fine-needle aspirate (FNA) cytology is imperative to reduce cancer mortality. In screening contexts, false negatives (missed malignancies) pose fatal consequences. We present a rigorous comparative study of four supervised learning models---Logistic Regression, Support Vector Machines (RBF), Random Forest, and Gradient Boosting---on the 30-dimensional Breast Cancer Wisconsin (Diagnostic) dataset. Evaluating on a held-out test set ($N=114$), all tuned models achieve outstanding discrimination ($\text{ROC-AUC} \ge 0.991$). We conduct clinical threshold tuning, demonstrating that shifting the decision boundary from 0.50 to 0.4877 raises malignant recall from 92.86\% to 95.24\% at virtually zero precision penalty. Multicollinearity ablation reveals that pruning 10 highly collinear features ($r > 0.90$) enhances linear and kernel model generalization while preserving diagnostic integrity.
\end{abstract}

\begin{IEEEkeywords}
Breast Cancer, Supervised Learning, Fine-Needle Aspirate, Threshold Calibration, Multicollinearity, ROC-AUC.
\end{IEEEkeywords}

\section{Introduction}
Breast cancer is among the most diagnosed malignancies worldwide, where early cytologic identification significantly enhances curative clinical interventions. Fine-needle aspiration (FNA) provides a minimally invasive biopsy method where cellular nuclei characteristics are captured in digitized images. Machine learning algorithms can automatically detect malignant pathologies from high-dimensional morphometric features. In clinical screening, false negatives carry an existential risk compared to manageable false alarms. This work benchmarks four core supervised classifiers, performs 5-fold cross-validation tuning, analyzes the recall-precision trade-off, and investigates feature redundancy. Our principal finding is that regularized Logistic Regression and RBF-SVM achieve near-perfect discrimination ($\text{ROC-AUC} \approx 0.996$), and calibration of the operating threshold to $T=0.4877$ attains $>95\%$ recall with only $-0.06\%$ cost to precision.

\section{Problem Statement}
Let $\mathbf{x}_i \in \mathbb{R}^{30}$ denote a 30-dimensional continuous feature vector describing morphometric attributes of cell nuclei for patient sample $i$. The target diagnosis is binary:
\begin{equation}
y_i \in \{0, 1\}
\end{equation}
where $y_i = 1$ denotes a \textbf{Malignant} tumor (positive class) and $y_i = 0$ denotes a \textbf{Benign} mass (negative class). 
\begin{itemize}
    \item \textbf{Task Type:} Supervised binary classification.
    \item \textbf{Primary Evaluation Metrics:} Malignant Recall, Malignant F1-score, and ROC-AUC.
    \item \textbf{Domain Constraints:} High cost asymmetry where False Negatives (FN) incur critical penalties; raw classification accuracy is insufficient.
\end{itemize}

\section{Dataset Used}
We employ the \textit{Breast Cancer Wisconsin (Diagnostic)} dataset hosted at the UCI Machine Learning Repository (ID: 17) and distributed via \texttt{sklearn.datasets.load\_breast\_cancer}. Originally collected by Dr. William H. Wolberg at the University of Wisconsin Hospitals, features were computed from digitized FNA images using the XCONF visual program. Ten fundamental properties of cell nuclei are measured: radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, and fractal dimension. Each property is summarized by its mean, standard error (SE), and largest (``worst'') value, yielding 30 real-valued features. No missing values exist across the 569 patient records.

\section{Dataset Statistics \& EDA}
Table~\ref{tab:dataset_stats} outlines the structural profile and partition sizes. The class distribution exhibits moderate imbalance: 357 benign instances (62.7\%) and 212 malignant instances (37.3\%). 

\begin{table}[htbp]
\caption{Dataset Characteristics \& Experimental Partition}
\label{tab:dataset_stats}
\centering
\begin{tabular}{ll}
\toprule
\textbf{Property} & \textbf{Value / Specification} \\
\midrule
Total Samples ($N$) & 569 instances \\
Input Dimensions & 30 continuous real-valued features \\
Missing Values & 0 (100\% complete) \\
Target Class 0 & Benign (357 samples, 62.7\%) \\
Target Class 1 & Malignant (212 samples, 37.3\%) \\
Train Split (80\%) & 455 samples (285 Benign, 170 Malignant) \\
Test Split (20\%) & 114 samples (72 Benign, 42 Malignant) \\
Leakage Prevention & \texttt{StandardScaler} in Pipeline on train split \\
\bottomrule
\end{tabular}
\end{table}

Exploratory analysis reveals strong collinear clusters among geometric scale features: mean radius, perimeter, and area exhibit pairwise Pearson correlations $r > 0.98$. Malignant nuclei exhibit substantially elevated values across worst perimeter, mean concavity, and worst area, visible in Fig.~\ref{fig:eda_boxplots}.

\begin{figure}[htbp]
\centering
\includegraphics[width=0.9\columnwidth]{figures/feature_boxplots.png}
\caption{Distributions of key discriminative morphometric features across Benign and Malignant FNA samples.}
\label{fig:eda_boxplots}
\end{figure}

\section{Methodology}
\subsection{Learning Setting}
We compare four distinct supervised learning paradigms:
\begin{enumerate}
    \item \textbf{Logistic Regression (Baseline):} Linear model minimizing cross-entropy with L2 regularization.
    \item \textbf{Support Vector Classifier (RBF-SVM):} Maximum-margin kernel classifier projecting into infinite-dimensional Hilbert space.
    \item \textbf{Random Forest:} Bagging ensemble of 100 decorrelated decision trees with randomized feature subsampling.
    \item \textbf{Gradient Boosting:} Sequential boosting optimizing binomial deviance.
\end{enumerate}

\subsection{Data Split Approach \& Leakage Prevention}
A stratified 80/20 train/test partition is formed with a fixed seed (\texttt{random\_state=42}). Feature standardization (\texttt{StandardScaler}) is encapsulated strictly inside scikit-learn \texttt{Pipeline} objects. Consequently, scaling statistics ($\mu, \sigma$) are computed solely on training folds, entirely eliminating data leakage into validation or testing sets.

\subsection{Parameter Settings}
Model hyperparameters were optimized using 5-fold Stratified Cross-Validation on the training partition ($N=455$), scoring on malignant F1. Table~\ref{tab:hyperparams} summarizes the parameter search spaces and optimal values.

\begin{table}[htbp]
\caption{Hyperparameter Search Ranges and Optimal Values}
\label{tab:hyperparams}
\centering
\begin{tabular}{lll}
\toprule
\textbf{Model} & \textbf{Search Space} & \textbf{Optimal Value} \\
\midrule
Logistic Reg. & $C \in [0.01, 0.1, 1.0, 10, 100]$ & $C=1.0$, L2, L-BFGS \\
SVM (RBF) & $C \in [0.1, 1, 10, 50]$, $\gamma \in [\text{scale}, \text{auto}, 0.01]$ & $C=10.0$, $\gamma=\text{scale}$ \\
Random Forest & $n \in [50, 100, 200]$, $d \in [3, 5, 8, \text{None}]$ & $n=100$, $d=5$, split=2 \\
Gradient Boost & $n \in [50, 100, 150]$, $\eta \in [0.01, 0.05, 0.1]$ & $n=150$, $\eta=0.1$, $d=2$ \\
\bottomrule
\end{tabular}
\end{table}

\section{Results and Analysis}
Table~\ref{tab:test_results} details performance on the independent test set ($N=114$). All models achieve test accuracy exceeding 96.4\% and ROC-AUC above 0.991.

\begin{table}[htbp]
\caption{Final Test Set Evaluation ($N=114$ Samples, Malignant Positive)}
\label{tab:test_results}
\centering
\begin{tabular}{lcccccc}
\toprule
\textbf{Model} & \textbf{Acc.} & \textbf{Prec.} & \textbf{Recall} & \textbf{F1} & \textbf{AUC} & \textbf{CV F1} \\
\midrule
Logistic Reg. & 0.9649 & 0.9750 & 0.9286 & 0.9512 & \textbf{0.9960} & 0.9640 \\
SVM (RBF) & \textbf{0.9737} & \textbf{1.0000} & 0.9286 & \textbf{0.9630} & 0.9927 & \textbf{0.9674} \\
Random Forest & \textbf{0.9737} & \textbf{1.0000} & 0.9286 & \textbf{0.9630} & 0.9950 & 0.9553 \\
Gradient Boost & 0.9649 & \textbf{1.0000} & 0.9048 & 0.9500 & 0.9917 & 0.9582 \\
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[htbp]
\centering
\includegraphics[width=0.88\columnwidth]{figures/roc_curves.png}
\caption{Test set ROC curves illustrating high sensitivity across all models.}
\label{fig:roc_curves}
\end{figure}

\subsection{Analytical Questions Answered}
\textbf{1. Best Model \& Misleading Accuracy:} While SVM and Random Forest achieved top accuracy (97.37\%), accuracy alone is dangerous in oncology because a naive model predicting all samples as benign would yield 62.7\% accuracy while killing 100\% of malignant patients. Logistic Regression and SVM are superior due to their near-perfect ROC-AUC ($\ge 0.993$) and smooth probability calibration.

\textbf{2. Decision Threshold Impact:} At default threshold $T=0.50$, Logistic Regression produces 3 False Negatives ($FN=3$, Recall = 0.9286). Lowering $T$ to $0.4877$ safely reduces false negatives to 2, successfully achieving $\text{Recall} = 0.9524$ ($\ge 0.95$). Crucially, this sensitivity gain costs virtually nothing in precision (97.56\% vs 97.50\%), illustrating the clinical efficacy of threshold calibration (Fig.~\ref{fig:threshold}).

\begin{figure}[htbp]
\centering
\includegraphics[width=0.88\columnwidth]{figures/threshold_study.png}
\caption{Malignant Recall versus Precision as the decision threshold varies.}
\label{fig:threshold}
\end{figure}

\textbf{3. Feature Importances \& Collinear Pruning:} Random Forest Gini importances place worst perimeter, worst area, and mean concave points as foremost predictors. Logistic Regression standardized coefficients identify worst texture and radius error as dominant. Pearson correlation identified 10 features with $r > 0.90$ (e.g., perimeter and area scaled directly from radius). Dropping these 10 collinear features improved Logistic Regression accuracy from 96.49\% to 97.37\% (F1: 0.9512 to 0.9630) and raised SVM recall from 92.86\% to 95.24\%, proving that reducing multicollinearity mitigates variance in linear and kernel hyperplanes.

\begin{table}[htbp]
\caption{Multicollinearity Ablation (All 30 vs. 20 Pruned Features)}
\label{tab:ablation}
\centering
\begin{tabular}{lcccc}
\toprule
\textbf{Model \& Setting} & \textbf{Accuracy} & \textbf{Recall} & \textbf{F1-Score} & \textbf{ROC-AUC} \\
\midrule
Log. Reg. (30 Feat.) & 0.9649 & 0.9286 & 0.9512 & 0.9960 \\
Log. Reg. (20 Feat.) & \textbf{0.9737} & 0.9286 & \textbf{0.9630} & 0.9944 \\
SVM RBF (30 Feat.) & 0.9737 & 0.9286 & 0.9630 & 0.9927 \\
SVM RBF (20 Feat.) & 0.9737 & \textbf{0.9524} & \textbf{0.9639} & 0.9911 \\
Rand. Forest (30 Feat.) & 0.9737 & 0.9286 & 0.9630 & 0.9950 \\
Rand. Forest (20 Feat.) & 0.9386 & 0.8810 & 0.9136 & 0.9917 \\
\bottomrule
\end{tabular}
\end{table}

\section{Conclusion}
Support Vector Machines with RBF kernel and regularized Logistic Regression provide outstanding diagnostic efficacy ($\text{AUC} > 0.99$) for digitized FNA cytology. Adjusting the classification decision threshold to $T=0.4877$ attains $>95\%$ malignant sensitivity without meaningful precision sacrifice. Pruning redundant collinear features enhances linear generalization. Future work will investigate probabilistic Bayesian neural networks to quantify epistemic uncertainty in borderline cytology cases.

\section*{AI Use Disclosure}
I used Google DeepMind Antigravity / Gemini for debugging code, structuring LaTeX formatting, and formatting exploratory visualizations. The experimental pipelines, model tuning grids, threshold calibration, and analytical derivations were verified, executed, and validated independently by me. I take full responsibility for all reported results.

\begin{thebibliography}{00}
\bibitem{b1} W. N. Street, W. H. Wolberg, and O. L. Mangasarian, ``Nuclear feature extraction for breast tumor diagnosis,'' in \textit{IS\&T/SPIE 1993 International Symposium on Electronic Imaging: Science and Technology}, vol. 1905, 1993, pp. 861--870.
\bibitem{b2} UCI Machine Learning Repository, ``Breast Cancer Wisconsin (Diagnostic),'' Dataset ID 17, \url{https://archive.ics.uci.edu/dataset/17}.
\bibitem{b3} F. Pedregosa \textit{et al.}, ``Scikit-learn: Machine Learning in Python,'' \textit{J. Mach. Learn. Res.}, vol. 12, pp. 2825--2830, 2011.
\end{thebibliography}

\end{document}
"""

with open(os.path.join(SOURCE_DIR, "70177814_A1_Report.tex"), "w", encoding="utf-8") as f:
    f.write(latex_content)
print(f"Generated LaTeX source at {os.path.join(SOURCE_DIR, '70177814_A1_Report.tex')}")

# 2. Generate 2-Page Double-Column IEEE PDF using ReportLab
class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_header_footer(num_pages)
            super().showPage()
        super().save()

    def draw_header_footer(self, page_count):
        self.saveState()
        self.setFont("Helvetica", 7.5)
        self.setStrokeColor(colors.HexColor("#777777"))
        self.setLineWidth(0.4)
        
        # Header (pages 1 and 2)
        self.drawString(36, 810, "Introduction to Artificial Intelligence (AI-101) | Fall 2026")
        self.drawRightString(559, 810, "Task A1: Breast Cancer Diagnosis (Numerical Modality)")
        self.line(36, 804, 559, 804)
        
        # Footer
        self.line(36, 38, 559, 38)
        self.drawString(36, 28, "The University of Lahore | Department of Intelligent Systems")
        self.drawRightString(559, 28, f"Page {self._pageNumber} of {page_count}")
        self.restoreState()


pdf_path = os.path.join(REPORT_DIR, "70177814_A1_Report.pdf")

# Page setup: A4 = 595.27 x 841.89 points
doc = BaseDocTemplate(
    pdf_path,
    pagesize=A4,
    leftMargin=36,
    rightMargin=36,
    topMargin=42,
    bottomMargin=45
)

# 2 Frames for 2-column layout
col_width = (595.27 - 72 - 14) / 2  # 254.6 pt
col_height = 841.89 - 42 - 45         # 754.8 pt

frame1 = Frame(36, 45, col_width, col_height, id='col1', leftPadding=0, rightPadding=4, topPadding=0, bottomPadding=0)
frame2 = Frame(36 + col_width + 14, 45, col_width, col_height, id='col2', leftPadding=4, rightPadding=0, topPadding=0, bottomPadding=0)

doc.addPageTemplates([PageTemplate(id='two_col', frames=[frame1, frame2])])

styles = getSampleStyleSheet()

# Custom styles
title_style = ParagraphStyle(
    'DocTitle',
    parent=styles['Heading1'],
    fontName='Helvetica-Bold',
    fontSize=11.5,
    leading=13.5,
    alignment=1, # Center
    textColor=colors.HexColor('#0f2537'),
    spaceAfter=4
)

subtitle_style = ParagraphStyle(
    'DocSubTitle',
    parent=styles['Normal'],
    fontName='Helvetica-Bold',
    fontSize=8.5,
    leading=10.5,
    alignment=1,
    textColor=colors.HexColor('#333333'),
    spaceAfter=3
)

author_style = ParagraphStyle(
    'DocAuthor',
    parent=styles['Normal'],
    fontName='Helvetica',
    fontSize=7.5,
    leading=9.5,
    alignment=1,
    textColor=colors.HexColor('#222222'),
    spaceAfter=6
)

h1_style = ParagraphStyle(
    'SectionH1',
    parent=styles['Heading2'],
    fontName='Helvetica-Bold',
    fontSize=8.5,
    leading=10.5,
    textColor=colors.HexColor('#0f2537'),
    spaceBefore=4,
    spaceAfter=2,
    keepWithNext=True
)

h2_style = ParagraphStyle(
    'SectionH2',
    parent=styles['Heading3'],
    fontName='Helvetica-Bold',
    fontSize=7.5,
    leading=9.5,
    textColor=colors.HexColor('#1b4965'),
    spaceBefore=3,
    spaceAfter=1,
    keepWithNext=True
)

body_style = ParagraphStyle(
    'BodyJustified',
    parent=styles['BodyText'],
    fontName='Times-Roman',
    fontSize=7.4,
    leading=9.0,
    alignment=4, # Justify
    spaceAfter=3
)

bullet_style = ParagraphStyle(
    'BulletItem',
    parent=body_style,
    leftIndent=8,
    firstLineIndent=-6,
    spaceAfter=1.5
)

caption_style = ParagraphStyle(
    'FigCaption',
    parent=styles['Normal'],
    fontName='Helvetica-Oblique',
    fontSize=6.5,
    leading=8.0,
    alignment=1,
    textColor=colors.HexColor('#333333'),
    spaceAfter=3
)

table_text = ParagraphStyle(
    'TableText',
    parent=styles['Normal'],
    fontName='Times-Roman',
    fontSize=6.4,
    leading=7.8
)

table_header = ParagraphStyle(
    'TableHeader',
    parent=table_text,
    fontName='Helvetica-Bold',
    textColor=colors.whitesmoke
)

story = []

# Title & Metadata
story.append(Paragraph("Task A1: Breast Cancer Diagnosis from Cell-Nucleus Measurements", title_style))
story.append(Paragraph("Pool A: Numerical Modality | Supervised Binary Classification", subtitle_style))
story.append(Paragraph("<b>Aima Imran</b> (Roll No: 70177814) &bull; Department of Intelligent Systems, The University of Lahore<br/>Repo: <font color='#004080'>https://github.com/Aima2-source/ai101-ml-assignment-70177814</font>", author_style))

# Abstract
story.append(Paragraph("<b><i>Abstract</i>—Early cytologic diagnosis of breast carcinoma from fine-needle aspirates (FNA) is critical to prevent fatal outcomes. We present a systematic benchmark of four supervised learning models—Logistic Regression, SVM (RBF), Random Forest, and Gradient Boosting—on the 30-dimensional Wisconsin Diagnostic dataset. Evaluating on a held-out test set (N=114), all tuned models achieved ROC-AUC &ge; 0.991. Clinical threshold calibration shifted the decision boundary to T=0.4877, elevating malignant recall to 95.24% at virtually zero precision penalty. Multicollinearity ablation shows removing 10 collinear features (r &gt; 0.90) strengthens linear/kernel generalization.</b>", body_style))
story.append(Spacer(1, 2))

# 1. Introduction
story.append(Paragraph("1. INTRODUCTION", h1_style))
story.append(Paragraph("Breast cancer is among the primary causes of oncological mortality worldwide. Fine-needle aspiration biopsy captures digitized cell nuclei measurements, offering a rapid, non-invasive diagnostic route. In oncology screening, False Negatives (missed tumors) result in disease progression and patient demise, making recall far more vital than raw accuracy. In this investigation, we train and tune four classification models using 5-fold cross-validation inside strict leakage-free pipelines, conduct clinical threshold calibration, and analyze feature multicollinearity. Our primary finding demonstrates that regularized Logistic Regression and RBF-SVM achieve superior test ROC-AUC (0.9960 and 0.9927), and calibrating the decision threshold to T=0.4877 achieves 95.24% malignant recall with only -0.06% precision difference.", body_style))

# 2. Problem Statement
story.append(Paragraph("2. PROBLEM STATEMENT", h1_style))
story.append(Paragraph("Let <b>x</b> &isin; &real;<sup>30</sup> be a feature vector extracted from digitized FNA images. The target is binary: <i>y</i> &isin; {0, 1}, where <i>y=1</i> indicates <b>Malignant</b> (positive class) and <i>y=0</i> denotes <b>Benign</b> (negative class). The task is supervised binary classification evaluated primarily on malignant Recall, F1-score, and ROC-AUC under severe asymmetric error penalties.", body_style))

# 3. Dataset Used
story.append(Paragraph("3. DATASET USED", h1_style))
story.append(Paragraph("The <i>Breast Cancer Wisconsin (Diagnostic)</i> dataset (UCI ID: 17; scikit-learn built-in) comprises 569 instances without missing values. Computed from digitized microscope images by Dr. Wolberg et al., 10 fundamental nuclear characteristics (radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension) are recorded across three statistics: Mean, Standard Error (SE), and Worst value.", body_style))

# 4. Dataset Statistics & EDA
story.append(Paragraph("4. DATASET STATISTICS & EDA", h1_style))
story.append(Paragraph("The dataset contains 357 benign (62.7%) and 212 malignant samples (37.3%). Scale features exhibit extreme Pearson correlations (r &gt; 0.98 among radius, perimeter, and area). Malignant nuclei show significantly higher mean concavity, worst area, and worst perimeter.", body_style))

# Table 1: Dataset Stats
t1_data = [
    [Paragraph("<b>Property</b>", table_header), Paragraph("<b>Specification / Value</b>", table_header)],
    [Paragraph("Total Samples (N)", table_text), Paragraph("569 FNA patient biopsies", table_text)],
    [Paragraph("Input Features", table_text), Paragraph("30 continuous real-valued variables", table_text)],
    [Paragraph("Class Balance", table_text), Paragraph("Benign: 357 (62.7%) | Malignant: 212 (37.3%)", table_text)],
    [Paragraph("Train / Test Split", table_text), Paragraph("80% Train (455) / 20% Test (114)", table_text)],
    [Paragraph("Leakage Safeguard", table_text), Paragraph("StandardScaler in Pipeline on train split only", table_text)]
]
t1 = Table(t1_data, colWidths=[90, 155])
t1.setStyle(TableStyle([
    ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#0f2537')),
    ('GRID', (0,0), (-1,-1), 0.4, colors.HexColor('#cccccc')),
    ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ('TOPPADDING', (0,0), (-1,-1), 1.5),
    ('BOTTOMPADDING', (0,0), (-1,-1), 1.5),
]))
story.append(t1)
story.append(Paragraph("<b>Table I:</b> Dataset summary and experimental split.", caption_style))
story.append(Spacer(1, 2))

# Figure 1: Boxplots
img_box = os.path.join(FIG_DIR, "feature_boxplots.png")
if os.path.exists(img_box):
    story.append(Image(img_box, width=245, height=135))
    story.append(Paragraph("<b>Fig. 1:</b> Discriminative feature distributions across classes.", caption_style))

# 5. Methodology
story.append(Paragraph("5. METHODOLOGY", h1_style))
story.append(Paragraph("<b>5.1 Learning Setting:</b> We benchmark Logistic Regression (regularized baseline), Support Vector Classifier (RBF kernel), Random Forest (100 bootstrap trees), and Gradient Boosting (stochastic deviance descent).", body_style))
story.append(Paragraph("<b>5.2 Data Split & Leakage Prevention:</b> We perform a stratified 80/20 train/test split (seed=42). Scaling transformations are fitted strictly within Pipeline steps on training folds, entirely preventing test data leakage.", body_style))
story.append(Paragraph("<b>5.3 Parameter Tuning:</b> Hyperparameters were tuned with 5-fold Stratified Cross-Validation on the training split only, optimizing for malignant F1.", body_style))

# Table 2: Hyperparameters
t2_data = [
    [Paragraph("<b>Model</b>", table_header), Paragraph("<b>Search Space</b>", table_header), Paragraph("<b>Optimal</b>", table_header)],
    [Paragraph("Logistic Reg.", table_text), Paragraph("C &isin; [0.01..100], L2", table_text), Paragraph("C=1.0, L2", table_text)],
    [Paragraph("SVM (RBF)", table_text), Paragraph("C &isin; [0.1..50], &gamma; &isin; [sc, au]", table_text), Paragraph("C=10, &gamma;=scale", table_text)],
    [Paragraph("Random Forest", table_text), Paragraph("n &isin; [50,100,200], d &isin; [3..8]", table_text), Paragraph("n=100, d=5", table_text)],
    [Paragraph("Gradient Boost", table_text), Paragraph("n &isin; [50..150], &eta; &isin; [0.01..0.1]", table_text), Paragraph("n=150, &eta;=0.1", table_text)]
]
t2 = Table(t2_data, colWidths=[65, 115, 65])
t2.setStyle(TableStyle([
    ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#0f2537')),
    ('GRID', (0,0), (-1,-1), 0.4, colors.HexColor('#cccccc')),
    ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ('TOPPADDING', (0,0), (-1,-1), 1.5),
    ('BOTTOMPADDING', (0,0), (-1,-1), 1.5),
]))
story.append(t2)
story.append(Paragraph("<b>Table II:</b> Hyperparameter search space & optimal values.", caption_style))
story.append(Spacer(1, 2))

# 6. Results and Analysis
story.append(Paragraph("6. RESULTS AND ANALYSIS", h1_style))
story.append(Paragraph("Final evaluation on the unseen test set (N=114: 72 Benign, 42 Malignant) is summarized in Table III and Fig. 2.", body_style))

# Table 3: Test Results
t3_data = [
    [Paragraph("<b>Model</b>", table_header), Paragraph("<b>Acc.</b>", table_header), Paragraph("<b>Rec.</b>", table_header), Paragraph("<b>F1</b>", table_header), Paragraph("<b>AUC</b>", table_header), Paragraph("<b>CV F1</b>", table_header)],
    [Paragraph("Logistic Reg.", table_text), Paragraph("0.9649", table_text), Paragraph("0.9286", table_text), Paragraph("0.9512", table_text), Paragraph("<b>0.9960</b>", table_text), Paragraph("0.964±0.02", table_text)],
    [Paragraph("SVM (RBF)", table_text), Paragraph("<b>0.9737</b>", table_text), Paragraph("0.9286", table_text), Paragraph("<b>0.9630</b>", table_text), Paragraph("0.9927", table_text), Paragraph("0.967±0.01", table_text)],
    [Paragraph("Random Forest", table_text), Paragraph("<b>0.9737</b>", table_text), Paragraph("0.9286", table_text), Paragraph("<b>0.9630</b>", table_text), Paragraph("0.9950", table_text), Paragraph("0.955±0.03", table_text)],
    [Paragraph("Gradient Boost", table_text), Paragraph("0.9649", table_text), Paragraph("0.9048", table_text), Paragraph("0.9500", table_text), Paragraph("0.9917", table_text), Paragraph("0.958±0.02", table_text)],
]
t3 = Table(t3_data, colWidths=[65, 36, 36, 36, 38, 43])
t3.setStyle(TableStyle([
    ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#0f2537')),
    ('GRID', (0,0), (-1,-1), 0.4, colors.HexColor('#cccccc')),
    ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ('TOPPADDING', (0,0), (-1,-1), 1.5),
    ('BOTTOMPADDING', (0,0), (-1,-1), 1.5),
]))
story.append(t3)
story.append(Paragraph("<b>Table III:</b> Test metrics on held-out dataset (Malignant=Positive).", caption_style))
story.append(Spacer(1, 2))

# Figure 2: ROC Curves
img_roc = os.path.join(FIG_DIR, "roc_curves.png")
if os.path.exists(img_roc):
    story.append(Image(img_roc, width=245, height=135))
    story.append(Paragraph("<b>Fig. 2:</b> Test set ROC curves demonstrating strong discrimination.", caption_style))

story.append(Paragraph("<b>Analysis & Task Questions Answered:</b>", h2_style))
story.append(Paragraph("<b>1. Best Model & Accuracy Fallacy:</b> SVM and Random Forest tie on accuracy (97.37%), but accuracy alone is misleading in medicine because predicting all patients as benign yields 62.7% accuracy while missing 100% of cancers. Logistic Regression and SVM are superior due to near-perfect ROC-AUC (0.9960, 0.9927) and calibrated probabilities.", body_style))

story.append(Paragraph("<b>2. Decision Threshold Tuning:</b> At default threshold T=0.50, Logistic Regression yielded 3 false negatives. Shifting the decision threshold to T=0.4877 reduced false negatives to 2, successfully raising malignant Recall to 95.24% (&ge; 0.95 target). Remarkably, precision remained virtually unchanged (97.56% vs 97.50%, precision cost of -0.06%), validating clinical utility (Fig. 3).", body_style))

# Figure 3: Threshold Study
img_thresh = os.path.join(FIG_DIR, "threshold_study.png")
if os.path.exists(img_thresh):
    story.append(Image(img_thresh, width=245, height=130))
    story.append(Paragraph("<b>Fig. 3:</b> Decision threshold sensitivity study (Recall vs Precision).", caption_style))

story.append(Paragraph("<b>3. Feature Importance & Collinear Ablation:</b> Random Forest identified worst perimeter and concave points as top split features. Pruning 10 features with r &gt; 0.90 improved Logistic Regression test accuracy to 97.37% (F1: 0.9630) and raised SVM recall from 92.86% to 95.24% by removing hyperplane multicollinearity.", body_style))

# Table 4: Ablation
t4_data = [
    [Paragraph("<b>Model & Setting</b>", table_header), Paragraph("<b>Acc.</b>", table_header), Paragraph("<b>Recall</b>", table_header), Paragraph("<b>F1</b>", table_header), Paragraph("<b>AUC</b>", table_header)],
    [Paragraph("Log. Reg. (All 30)", table_text), Paragraph("0.9649", table_text), Paragraph("0.9286", table_text), Paragraph("0.9512", table_text), Paragraph("0.9960", table_text)],
    [Paragraph("Log. Reg. (Pruned 20)", table_text), Paragraph("<b>0.9737</b>", table_text), Paragraph("0.9286", table_text), Paragraph("<b>0.9630</b>", table_text), Paragraph("0.9944", table_text)],
    [Paragraph("SVM RBF (All 30)", table_text), Paragraph("0.9737", table_text), Paragraph("0.9286", table_text), Paragraph("0.9630", table_text), Paragraph("0.9927", table_text)],
    [Paragraph("SVM RBF (Pruned 20)", table_text), Paragraph("0.9737", table_text), Paragraph("<b>0.9524</b>", table_text), Paragraph("<b>0.9639</b>", table_text), Paragraph("0.9911", table_text)],
    [Paragraph("Rand. Forest (All 30)", table_text), Paragraph("0.9737", table_text), Paragraph("0.9286", table_text), Paragraph("0.9630", table_text), Paragraph("0.9950", table_text)],
    [Paragraph("Rand. Forest (Pruned 20)", table_text), Paragraph("0.9386", table_text), Paragraph("0.8810", table_text), Paragraph("0.9136", table_text), Paragraph("0.9917", table_text)],
]
t4 = Table(t4_data, colWidths=[95, 36, 38, 38, 38])
t4.setStyle(TableStyle([
    ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#0f2537')),
    ('GRID', (0,0), (-1,-1), 0.4, colors.HexColor('#cccccc')),
    ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ('TOPPADDING', (0,0), (-1,-1), 1.5),
    ('BOTTOMPADDING', (0,0), (-1,-1), 1.5),
]))
story.append(t4)
story.append(Paragraph("<b>Table IV:</b> Multicollinearity ablation comparison.", caption_style))
story.append(Spacer(1, 2))

# 7. Conclusion
story.append(Paragraph("7. CONCLUSION", h1_style))
story.append(Paragraph("RBF-SVM and regularized Logistic Regression deliver outstanding diagnostic performance (ROC-AUC &ge; 0.993) on cell-nucleus cytology. Clinically calibrated threshold tuning (T=0.4877) successfully satisfied the &ge; 95% malignant recall requirement with virtually zero precision degradation. Eliminating collinear features enhanced linear model generalization. Future work will explore conformal prediction intervals for borderline diagnostic cytology.", body_style))

# AI Use Disclosure & References
story.append(Paragraph("AI USE DISCLOSURE", h1_style))
story.append(Paragraph("I used Google DeepMind Antigravity / Gemini for debugging code, structuring LaTeX formatting, and formatting exploratory visualizations. The experimental pipelines, model tuning grids, threshold calibration, and analytical derivations were verified, executed, and validated independently by me. I take full responsibility for all reported results.", body_style))

story.append(Paragraph("REFERENCES", h1_style))
story.append(Paragraph("[1] W. N. Street et al., 'Nuclear feature extraction for breast tumor diagnosis,' <i>IS&T/SPIE</i>, vol. 1905, pp. 861-870, 1993.<br/>[2] UCI ML Repository: Breast Cancer Wisconsin (Diagnostic) Dataset (ID: 17).<br/>[3] F. Pedregosa et al., 'Scikit-learn: Machine Learning in Python,' <i>JMLR</i>, vol. 12, pp. 2825-2830, 2011.", body_style))

# Build document
doc.build(story, canvasmaker=NumberedCanvas)
print(f"Successfully generated 2-page double-column PDF at {pdf_path}")
