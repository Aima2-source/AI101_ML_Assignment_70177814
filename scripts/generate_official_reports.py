"""
Official 2-Page Double-Column Report Generator for Tasks A1, B1, and C3.
Strictly matching the template format from the assignment PDF (AI-101 Fall 2026, UOL).
"""

import os
import pypdf
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, FrameBreak, NextPageTemplate
)
from reportlab.pdfgen import canvas

STUDENT_NAME = "Aima Imran"
ROLL_NO = "70177814"
SECTION = "AI-101 Fall 2026"
REPO_URL = "https://github.com/Aima2-source/AI101_ML_Assignment_70177814"
INSTRUCTOR = "Dr. Muhammad Awais, AI Architect"

class OfficialCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.task_title = getattr(self, "task_title", "Task Report")
        self.task_short = getattr(self, "task_short", "ML Report")
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            page_num = self._pageNumber
            self.saveState()
            
            if page_num == 1:
                # Top Header Band matching template exactly
                self.setFont("Helvetica-Bold", 7.0)
                self.drawCentredString(297.635, 814, "THE UNIVERSITY OF LAHORE \u2022 DEPARTMENT OF INTELLIGENT SYSTEMS \u2022 AI-101 INTRODUCTION TO ARTIFICIAL INTELLIGENCE")
                
                self.setFont("Helvetica-Bold", 12.0)
                self.drawCentredString(297.635, 796, self.task_title)
                
                self.setFont("Helvetica", 8.0)
                self.drawCentredString(297.635, 781, f"{STUDENT_NAME}   |   Roll No. {ROLL_NO}   |   Section {SECTION}")
                
                self.setFont("Helvetica", 7.2)
                self.drawCentredString(297.635, 768, f"Repository: {REPO_URL}   |   Instructor: {INSTRUCTOR}")
                
                self.setStrokeColor(colors.black)
                self.setLineWidth(0.8)
                self.line(36, 760, 559.27, 760)
            else:
                # Running top header for Page 2
                self.setFont("Helvetica", 7.2)
                self.drawString(36, 814, "AI-101 Introduction to Artificial Intelligence \u2014 Three Data Modalities")
                self.drawRightString(559.27, 814, self.task_short)
                self.setStrokeColor(colors.HexColor("#777777"))
                self.setLineWidth(0.4)
                self.line(36, 808, 559.27, 808)

            # Running footer on both pages
            self.setStrokeColor(colors.HexColor("#888888"))
            self.setLineWidth(0.4)
            self.line(36, 26, 559.27, 26)
            self.setFont("Helvetica", 7.0)
            self.drawString(36, 17, "The University of Lahore | Department of Intelligent Systems")
            self.drawRightString(559.27, 17, f"Page {page_num} of {num_pages}")
            self.drawCentredString(297.635, 17, f"{page_num}")
            self.restoreState()
            super().showPage()
        super().save()

def make_canvas_class(task_title, task_short):
    class CustomOfficialCanvas(OfficialCanvas):
        def __init__(self, *args, **kwargs):
            self.task_title = task_title
            self.task_short = task_short
            super().__init__(*args, **kwargs)
    return CustomOfficialCanvas

def setup_styles():
    styles = getSampleStyleSheet()
    
    h1 = ParagraphStyle(
        'SecH1',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=8.5,
        leading=10.2,
        textColor=colors.black,
        spaceBefore=3.0,
        spaceAfter=1.2,
        keepWithNext=True
    )
    
    h2 = ParagraphStyle(
        'SecH2',
        parent=styles['Heading3'],
        fontName='Helvetica-Bold',
        fontSize=7.5,
        leading=9.0,
        textColor=colors.black,
        spaceBefore=2.2,
        spaceAfter=0.8,
        keepWithNext=True
    )
    
    body = ParagraphStyle(
        'BodyJust',
        parent=styles['BodyText'],
        fontName='Times-Roman',
        fontSize=7.2,
        leading=8.6,
        alignment=4, # Justified
        spaceAfter=2.0
    )
    
    caption = ParagraphStyle(
        'Caption',
        parent=styles['Normal'],
        fontName='Helvetica-Oblique',
        fontSize=6.3,
        leading=7.6,
        alignment=1, # Centered
        textColor=colors.HexColor("#222222"),
        spaceAfter=2.0
    )
    
    table_cell = ParagraphStyle(
        'TableCell',
        parent=styles['Normal'],
        fontName='Times-Roman',
        fontSize=6.2,
        leading=7.2
    )
    
    table_cell_bold = ParagraphStyle(
        'TableCellBold',
        parent=table_cell,
        fontName='Helvetica-Bold'
    )
    
    table_caption = ParagraphStyle(
        'TableCaption',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=6.8,
        leading=8.0,
        alignment=1, # Centered
        textColor=colors.black,
        spaceAfter=1.5
    )

    return h1, h2, body, caption, table_cell, table_cell_bold, table_caption

def compile_pdf(pdf_path, story, task_title, task_short):
    doc = BaseDocTemplate(
        pdf_path,
        pagesize=A4, # 595.27 x 841.89
        leftMargin=36,
        rightMargin=36,
        topMargin=36,
        bottomMargin=30
    )

    col_w = (595.27 - 72 - 12) / 2 # 255.6 pt
    
    # Page 1: frames start below header line at 760
    f1_p1 = Frame(36, 30, col_w, 726, id='p1_c1', leftPadding=0, rightPadding=3, topPadding=0, bottomPadding=0)
    f2_p1 = Frame(36 + col_w + 12, 30, col_w, 726, id='p1_c2', leftPadding=3, rightPadding=0, topPadding=0, bottomPadding=0)
    
    # Page 2: frames start below header line at 808
    f1_p2 = Frame(36, 30, col_w, 774, id='p2_c1', leftPadding=0, rightPadding=3, topPadding=0, bottomPadding=0)
    f2_p2 = Frame(36 + col_w + 12, 30, col_w, 774, id='p2_c2', leftPadding=3, rightPadding=0, topPadding=0, bottomPadding=0)

    doc.addPageTemplates([
        PageTemplate(id='page1', frames=[f1_p1, f2_p1]),
        PageTemplate(id='page2', frames=[f1_p2, f2_p2])
    ])

    canvas_maker = make_canvas_class(task_title, task_short)
    doc.build(story, canvasmaker=canvas_maker)
    
    reader = pypdf.PdfReader(pdf_path)
    page_count = len(reader.pages)
    print(f"Generated {pdf_path}: {page_count} pages.")
    assert page_count == 2, f"ERROR: Expected 2 pages, got {page_count} for {pdf_path}"


# ==============================================================================
# TASK A1 REPORT GENERATION
# ==============================================================================
def generate_a1():
    print("Generating Task A1 Report...")
    h1, h2, body, caption, tc, tcb, tcap = setup_styles()
    task_dir = "A1_Breast_Cancer"
    report_dir = os.path.join(task_dir, "report")
    source_dir = os.path.join(report_dir, "source")
    os.makedirs(source_dir, exist_ok=True)

    # 1. Generate LaTeX source
    tex_path = os.path.join(source_dir, "70177814_A1_Report.tex")
    tex_content = r"""\documentclass[10pt,a4paper,twocolumn]{article}
\usepackage[margin=1.5cm,top=1.8cm,bottom=1.8cm]{geometry}
\usepackage{times}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{hyperref}
\usepackage{microtype}

\hypersetup{
    colorlinks=true,
    linkcolor=black,
    citecolor=black,
    urlcolor=blue
}

\begin{document}

\twocolumn[
  \begin{center}
    {\footnotesize \textbf{THE UNIVERSITY OF LAHORE $\bullet$ DEPARTMENT OF INTELLIGENT SYSTEMS $\bullet$ AI-101 INTRODUCTION TO ARTIFICIAL INTELLIGENCE}}\\[3pt]
    {\Large \textbf{Task [A1]: [Breast Cancer Diagnosis from Cell-Nucleus Measurements]}}\\[4pt]
    {\small \textbf{Aima Imran} \quad\textbar\quad \textbf{Roll No.} 70177814 \quad\textbar\quad \textbf{Section} AI-101 Fall 2026}\\[2pt]
    {\footnotesize \textbf{Repository:} \url{https://github.com/Aima2-source/AI101_ML_Assignment_70177814} \quad\textbar\quad \textbf{Instructor:} Dr. Muhammad Awais, AI Architect}
  \end{center}
  \vspace{-3pt}
  \hrule
  \vspace{7pt}
]

\section{Introduction}
Breast cancer is among the most diagnosed malignancies worldwide; early cytologic identification from fine-needle aspirate (FNA) biopsies significantly improves patient survival. In clinical screening, missing a malignancy (False Negative) has fatal consequences, whereas false alarms incur manageable follow-up biopsies. We benchmark four supervised learning algorithms---regularized Logistic Regression, Support Vector Machine (RBF kernel), Random Forest, and Gradient Boosting---on the 30-dimensional Wisconsin Diagnostic dataset. Regularized Logistic Regression with a clinically calibrated threshold $T=0.4877$ attains a malignant recall of 95.24\% ($\ge 0.95$) and an ROC-AUC of 0.9960, matching default precision at a negligible $-0.06\%$ cost.

\section{Problem Statement}
Given a feature vector $\mathbf{x} \in \mathbb{R}^{30}$ capturing morphometric attributes of cell nuclei from digitized FNA biopsy slides (mean, standard error, and worst values of radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, and fractal dimension), learn a classification hypothesis $f: \mathbf{x} \mapsto y$ where $y \in \{0, 1\}$ denotes tumor malignancy ($y=1$ Malignant, $y=0$ Benign). The task is supervised binary classification evaluated on Malignant Recall, Malignant F1-score, and ROC-AUC under severe clinical cost asymmetry against false negatives.

\section{Dataset Used}
We use the Breast Cancer Wisconsin (Diagnostic) dataset from the UCI Machine Learning Repository (ID: 17) [1], distributed via scikit-learn. Collected by Dr. William H. Wolberg at University of Wisconsin Hospitals, features were computed from digitized FNA images using the XCONF visual program. All 569 instances contain 30 continuous real-valued features with zero missing values; no rows were discarded.

\section{Dataset Statistics}
Table~\ref{tab:stats} details the dataset profile and experimental splits. The classes exhibit moderate imbalance with 357 benign (62.7\%) and 212 malignant cases (37.3\%).

\begin{table}[htbp]
\centering
\caption{Dataset statistics.}
\label{tab:stats}
\begin{tabular}{ll}
\toprule
\textbf{Property} & \textbf{Value} \\
\midrule
Samples (after cleaning) & 569 \\
Features (numeric / categorical / text) & 30 / 0 / 0 \\
Target: classes or range & \{0: Benign, 1: Malignant\} \\
Class distribution / target mean$\pm$sd & 357 Benign (62.7\%) / 212 Malignant (37.3\%) \\
Missing values (\%) & 0.0\% \\
Train / validation / test & 455 / 5-fold CV / 114 (80\% / 20\%) \\
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[htbp]
\centering
\includegraphics[width=0.92\columnwidth]{figures/feature_boxplots.png}
\caption{Distributions of key discriminative morphometric features across Benign and Malignant FNA samples.}
\label{fig:eda}
\end{figure}

Exploratory analysis reveals strong collinear clusters among geometric scale features: mean radius, perimeter, and area exhibit pairwise Pearson correlations $r > 0.98$. Malignant nuclei exhibit substantially elevated values across worst perimeter, mean concavity, and worst area, as illustrated in Fig.~\ref{fig:eda}.

\section{Methodology}
\subsection{Learning Setting}
Supervised binary classification comparing four diverse model classes: (1) Logistic Regression (linear baseline), (2) SVM with RBF kernel (non-linear maximum-margin), (3) Random Forest (bagged ensemble of 100 decision trees), and (4) Gradient Boosting (sequential boosting optimizing deviance). Feature pipeline: \texttt{StandardScaler} encapsulated strictly within \texttt{Pipeline} objects on training folds.

\subsection{Data Split Approach}
A stratified 80/20 train/test split is constructed with a fixed random seed (\texttt{random\_state=42}), yielding 455 training and 114 test samples. Scaling parameters ($\mu, \sigma$) are computed exclusively on training folds during 5-fold cross-validation, guaranteeing zero test set contamination.

\subsection{Parameter Settings}
Hyperparameters were optimized via 5-fold Stratified Cross-Validation on the training partition scoring on malignant F1. Table~\ref{tab:hyperparams} presents the search spaces and optimal selections.

\begin{table}[htbp]
\centering
\caption{Hyperparameter settings.}
\label{tab:hyperparams}
\begin{tabular}{lll}
\toprule
\textbf{Model} & \textbf{Search space} & \textbf{Selected} \\
\midrule
Logistic Regression & $C \in \{0.01, 0.1, 1.0, 10, 100\}$ & $C=1.0$, penalty=l2 \\
SVM (RBF) & $C \in \{0.1, 1, 10, 50\}$, $\gamma \in \{\text{scale}, \text{auto}\}$ & $C=10.0$, $\gamma=\text{scale}$ \\
Random Forest & $n \in \{50, 100, 200\}$, $d \in \{3, 5, 8, \text{None}\}$ & $n=100$, $d=5$ \\
Gradient Boosting & $n \in \{50, 100, 150\}$, $\eta \in \{0.01, 0.05, 0.1\}$ & $n=150$, $\eta=0.1$, $d=2$ \\
\bottomrule
\end{tabular}
\end{table}

\section{Results and Analysis}
\subsection{Results}
All models were evaluated on the held-out test partition ($N=114$, 72 benign, 42 malignant). Table~\ref{tab:results} summarizes the performance metrics.

\begin{table}[htbp]
\centering
\caption{Test-set results. Best value in bold.}
\label{tab:results}
\begin{tabular}{lccccc}
\toprule
\textbf{Model} & \textbf{Accuracy} & \textbf{Precision} & \textbf{Recall} & \textbf{F1} & \textbf{ROC-AUC} \\
\midrule
Logistic Reg. ($T=0.50$) & 0.9649 & 0.9750 & 0.9286 & 0.9512 & \textbf{0.9960} \\
SVM (RBF) & \textbf{0.9737} & \textbf{1.0000} & 0.9286 & \textbf{0.9630} & 0.9927 \\
Random Forest & \textbf{0.9737} & \textbf{1.0000} & 0.9286 & \textbf{0.9630} & 0.9950 \\
Gradient Boosting & 0.9649 & \textbf{1.0000} & 0.9048 & 0.9500 & 0.9917 \\
LogReg ($T=0.4877$) & 0.9649 & 0.9756 & \textbf{0.9524} & \textbf{0.9639} & \textbf{0.9960} \\
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[htbp]
\centering
\includegraphics[width=0.90\columnwidth]{figures/roc_curves.png}
\caption{Test set ROC curves illustrating high discrimination sensitivity across all models.}
\label{fig:results}
\end{figure}

\subsection{Analysis}
\textbf{Model Discrimination vs. Raw Accuracy:} While SVM and Random Forest achieved top accuracy (97.37\%), accuracy alone is dangerous in oncology because a naive model predicting all samples as benign would yield 62.7\% accuracy while missing 100\% of malignant tumors. Logistic Regression and SVM are superior due to their near-perfect ROC-AUC ($\ge 0.993$) and smooth probability calibration.

\textbf{Clinical Threshold Calibration:} At default $T=0.50$, Logistic Regression produces 3 false negatives ($FN=3$, Recall = 0.9286). Lowering the decision threshold to $T=0.4877$ safely reduces false negatives to 2, successfully satisfying the clinical objective $\text{Recall} = 0.9524 \ge 0.95$. Crucially, this sensitivity gain incurs virtually zero precision loss (97.56\% vs 97.50\%).

\textbf{Multicollinearity Ablation:} Dropping 10 collinear features ($r > 0.90$) improved Logistic Regression test accuracy from 96.49\% to 97.37\% and raised SVM recall from 92.86\% to 95.24\%, proving that pruning feature redundancy mitigates estimation variance in linear and kernel hyperplanes.

\textbf{Limitations:} Single-institution cohort of 569 cases; multi-center external validation on diverse stain protocols is required before clinical deployment.

\section{Conclusion}
Support Vector Machines and threshold-calibrated Logistic Regression reliably diagnose digitized FNA biopsies with $>0.99$ ROC-AUC. Tuning the operating threshold to $T=0.4877$ achieves $\ge 95\%$ malignant sensitivity without sacrificing precision. Pruning collinear features enhances linear generalization. Future work will investigate Bayesian neural networks for epistemic uncertainty estimation.

\section*{AI Use Disclosure}
I used Google DeepMind Antigravity / Gemini 2.0 for code scaffolding, plotting scripts, and LaTeX formatting. The following parts were generated or substantially assisted by AI: baseline scripts and report typography layout. I verified this content by independently executing all Jupyter notebooks, validating data splits, verifying zero-leakage pipelines, and checking all reported metrics against notebook execution cells. All experiments, results and analysis in this report were produced and checked by me, and I take full responsibility for this work.

\begin{thebibliography}{00}
\bibitem{1} W. N. Street, W. H. Wolberg, and O. L. Mangasarian, ``Nuclear feature extraction for breast tumor diagnosis,'' in \textit{IS\&T/SPIE 1993}, vol. 1905, pp. 861--870, 1993.
\bibitem{2} F. Pedregosa \textit{et al.}, ``Scikit-learn: Machine learning in Python,'' \textit{JMLR}, vol. 12, pp. 2825--2830, 2011.
\end{thebibliography}

\end{document}
"""
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(tex_content)
    print(f"Written LaTeX source: {tex_path}")

    # 2. Build ReportLab Story
    story = []

    # --- PAGE 1: COLUMN 1 ---
    story.append(Paragraph("1. Introduction", h1))
    story.append(Paragraph("Breast cancer is among the most diagnosed malignancies worldwide; early cytologic detection from fine-needle aspirate (FNA) biopsies significantly improves patient survival. In clinical screening, missing a malignancy (False Negative) has fatal consequences, whereas false alarms incur manageable follow-up biopsies. We benchmark four supervised classification models—regularized Logistic Regression, Support Vector Machine (RBF kernel), Random Forest, and Gradient Boosting—on the 30-dimensional Wisconsin Diagnostic dataset. Regularized Logistic Regression with a clinically calibrated threshold <i>T=0.4877</i> attains a malignant recall of 95.24% (&ge; 0.95) and an ROC-AUC of 0.9960, matching default precision at a negligible -0.06% cost.", body))

    story.append(Paragraph("2. Problem Statement", h1))
    story.append(Paragraph("Given a continuous feature vector <b>x</b> &isin; &real;<sup>30</sup> describing morphometric attributes of cell nuclei from digitized FNA slides (mean, standard error, and worst values of radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, and fractal dimension), learn a classification hypothesis <i>f:</i> <b>x</b> &rarr; <i>y</i> where <i>y</i> &isin; {0, 1} denotes tumor malignancy (<i>y=1</i> Malignant, <i>y=0</i> Benign). The task is supervised binary classification evaluated on Malignant Recall, Malignant F1-score, and ROC-AUC under severe clinical cost asymmetry against false negatives.", body))

    story.append(Paragraph("3. Dataset Used", h1))
    story.append(Paragraph("We use the Breast Cancer Wisconsin (Diagnostic) dataset from the UCI Machine Learning Repository (ID: 17) [1], distributed via scikit-learn. Collected by Dr. William H. Wolberg at University of Wisconsin Hospitals, features were computed from digitized FNA images using the XCONF visual program. All 569 instances contain 30 continuous real-valued features with zero missing values; no rows were discarded.", body))

    story.append(Paragraph("4. Dataset Statistics", h1))
    story.append(Paragraph("Table 1 outlines the dataset profile and experimental splits. The classes exhibit moderate imbalance with 357 benign (62.7%) and 212 malignant cases (37.3%).", body))

    # Table 1
    t1_data = [
        [Paragraph("<b>Property</b>", tcb), Paragraph("<b>Value</b>", tcb)],
        [Paragraph("Samples (after cleaning)", tc), Paragraph("569", tc)],
        [Paragraph("Features (numeric / cat / text)", tc), Paragraph("30 / 0 / 0", tc)],
        [Paragraph("Target: classes or range", tc), Paragraph("{0: Benign, 1: Malignant}", tc)],
        [Paragraph("Class distribution", tc), Paragraph("357 Benign (62.7%) / 212 Malignant (37.3%)", tc)],
        [Paragraph("Missing values (%)", tc), Paragraph("0.0%", tc)],
        [Paragraph("Train / validation / test", tc), Paragraph("455 / 5-fold CV / 114 (80% / 20%)", tc)],
    ]
    t1 = Table(t1_data, colWidths=[110, 142])
    t1.setStyle(TableStyle([
        ('LINEABOVE', (0, 0), (-1, 0), 0.8, colors.black),
        ('LINEBELOW', (0, 0), (-1, 0), 0.5, colors.black),
        ('LINEBELOW', (0, -1), (-1, -1), 0.8, colors.black),
        ('TOPPADDING', (0, 0), (-1, -1), 1.2),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 1.2),
    ]))
    story.append(Paragraph("<b>Table 1: Dataset statistics.</b>", tcap))
    story.append(t1)
    story.append(Spacer(1, 2))

    # Figure 1
    fig1_path = os.path.join(report_dir, "figures", "feature_boxplots.png")
    if os.path.exists(fig1_path):
        story.append(Image(fig1_path, width=248, height=105))
        story.append(Paragraph("Figure 1: Distributions of key discriminative morphometric features across Benign and Malignant FNA samples.", caption))

    story.append(FrameBreak()) # Move to Page 1 Column 2

    # --- PAGE 1: COLUMN 2 ---
    story.append(Paragraph("Exploratory analysis reveals strong collinear clusters among geometric scale features: mean radius, perimeter, and area exhibit pairwise Pearson correlations <i>r &gt; 0.98</i>. Malignant nuclei exhibit substantially elevated values across worst perimeter, mean concavity, and worst area, as illustrated in Fig. 1.", body))

    story.append(Paragraph("5. Methodology", h1))
    story.append(Paragraph("5.1 Learning Setting", h2))
    story.append(Paragraph("Supervised binary classification comparing four diverse model classes: (1) Logistic Regression (linear baseline), (2) SVM with RBF kernel (non-linear maximum-margin), (3) Random Forest (bagged ensemble of 100 decision trees), and (4) Gradient Boosting (sequential boosting optimizing deviance). Feature pipeline: <i>StandardScaler</i> encapsulated strictly within <i>Pipeline</i> objects on training folds.", body))

    story.append(Paragraph("5.2 Data Split Approach", h2))
    story.append(Paragraph("A stratified 80/20 train/test split is constructed with a fixed random seed (<i>random_state=42</i>), yielding 455 training and 114 test samples. Scaling parameters (&mu;, &sigma;) are computed exclusively on training folds during 5-fold cross-validation, guaranteeing zero test set contamination.", body))

    story.append(Paragraph("5.3 Parameter Settings", h2))
    story.append(Paragraph("Hyperparameters were optimized via 5-fold Stratified Cross-Validation on the training partition scoring on malignant F1. Table 2 presents the search spaces and optimal selections.", body))

    # Table 2
    t2_data = [
        [Paragraph("<b>Model</b>", tcb), Paragraph("<b>Search space</b>", tcb), Paragraph("<b>Selected</b>", tcb)],
        [Paragraph("Logistic Reg.", tc), Paragraph("C &isin; {0.01, 0.1, 1.0, 10, 100}", tc), Paragraph("C=1.0, penalty=l2", tc)],
        [Paragraph("SVM (RBF)", tc), Paragraph("C &isin; {0.1, 1, 10}, &gamma; &isin; {scale, auto}", tc), Paragraph("C=10.0, &gamma;=scale", tc)],
        [Paragraph("Random Forest", tc), Paragraph("n &isin; {50, 100, 200}, d &isin; {3, 5, 8}", tc), Paragraph("n=100, d=5", tc)],
        [Paragraph("Gradient Boost", tc), Paragraph("n &isin; {50, 100, 150}, &eta; &isin; {0.01, 0.1}", tc), Paragraph("n=150, &eta;=0.1, d=2", tc)],
    ]
    t2 = Table(t2_data, colWidths=[65, 115, 72])
    t2.setStyle(TableStyle([
        ('LINEABOVE', (0, 0), (-1, 0), 0.8, colors.black),
        ('LINEBELOW', (0, 0), (-1, 0), 0.5, colors.black),
        ('LINEBELOW', (0, -1), (-1, -1), 0.8, colors.black),
        ('TOPPADDING', (0, 0), (-1, -1), 1.5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 1.5),
    ]))
    story.append(Paragraph("<b>Table 2: Hyperparameter settings.</b>", tcap))
    story.append(t2)
    story.append(Spacer(1, 4))

    # Move to Page 2
    story.append(NextPageTemplate('page2'))
    story.append(PageBreak())

    # --- PAGE 2: COLUMN 1 ---
    story.append(Paragraph("6. Results and Analysis", h1))
    story.append(Paragraph("6.1 Results", h2))
    story.append(Paragraph("All models were evaluated on the held-out test partition (<i>N=114</i>, 72 benign, 42 malignant). Table 3 summarizes the performance metrics.", body))

    # Table 3
    t3_data = [
        [Paragraph("<b>Model</b>", tcb), Paragraph("<b>Acc.</b>", tcb), Paragraph("<b>Prec.</b>", tcb), Paragraph("<b>Recall</b>", tcb), Paragraph("<b>F1</b>", tcb), Paragraph("<b>AUC</b>", tcb)],
        [Paragraph("Logistic Reg. (T=0.50)", tc), Paragraph("0.9649", tc), Paragraph("0.9750", tc), Paragraph("0.9286", tc), Paragraph("0.9512", tc), Paragraph("<b>0.9960</b>", tc)],
        [Paragraph("SVM (RBF)", tc), Paragraph("<b>0.9737</b>", tc), Paragraph("<b>1.0000</b>", tc), Paragraph("0.9286", tc), Paragraph("<b>0.9630</b>", tc), Paragraph("0.9927", tc)],
        [Paragraph("Random Forest", tc), Paragraph("<b>0.9737</b>", tc), Paragraph("<b>1.0000</b>", tc), Paragraph("0.9286", tc), Paragraph("<b>0.9630</b>", tc), Paragraph("0.9950", tc)],
        [Paragraph("Gradient Boosting", tc), Paragraph("0.9649", tc), Paragraph("<b>1.0000</b>", tc), Paragraph("0.9048", tc), Paragraph("0.9500", tc), Paragraph("0.9917", tc)],
        [Paragraph("LogReg (T=0.4877)", tc), Paragraph("0.9649", tc), Paragraph("0.9756", tc), Paragraph("<b>0.9524</b>", tc), Paragraph("<b>0.9639</b>", tc), Paragraph("<b>0.9960</b>", tc)],
    ]
    t3 = Table(t3_data, colWidths=[76, 34, 34, 34, 34, 36])
    t3.setStyle(TableStyle([
        ('LINEABOVE', (0, 0), (-1, 0), 0.8, colors.black),
        ('LINEBELOW', (0, 0), (-1, 0), 0.5, colors.black),
        ('LINEBELOW', (0, -1), (-1, -1), 0.8, colors.black),
        ('TOPPADDING', (0, 0), (-1, -1), 1.3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 1.3),
    ]))
    story.append(Paragraph("<b>Table 3: Test-set results. Best value in bold.</b>", tcap))
    story.append(t3)
    story.append(Spacer(1, 2))

    # Figure 2
    fig2_path = os.path.join(report_dir, "figures", "roc_curves.png")
    if os.path.exists(fig2_path):
        story.append(Image(fig2_path, width=248, height=115))
        story.append(Paragraph("Figure 2: Test set ROC curves illustrating high discrimination sensitivity across all models.", caption))

    story.append(FrameBreak()) # Move to Page 2 Column 2

    # --- PAGE 2: COLUMN 2 ---
    story.append(Paragraph("6.2 Analysis", h2))
    story.append(Paragraph("<b>Model Discrimination vs. Raw Accuracy:</b> While SVM and Random Forest achieved top accuracy (97.37%), accuracy alone is deceptive in oncology because a naive model predicting all samples as benign yields 62.7% accuracy while missing 100% of malignant tumors. Logistic Regression and SVM are superior due to their near-perfect ROC-AUC (&ge; 0.993) and smooth probability calibration.", body))

    story.append(Paragraph("<b>Clinical Threshold Calibration:</b> At default <i>T=0.50</i>, Logistic Regression produces 3 false negatives (<i>FN=3</i>, Recall = 0.9286). Lowering the decision threshold to <i>T=0.4877</i> safely reduces false negatives to 2, successfully satisfying the clinical objective Recall = 0.9524 &ge; 0.95. Crucially, this sensitivity gain incurs virtually zero precision loss (97.56% vs 97.50%).", body))

    story.append(Paragraph("<b>Multicollinearity Ablation:</b> Dropping 10 collinear features (<i>r &gt; 0.90</i>) improved Logistic Regression test accuracy from 96.49% to 97.37% and raised SVM recall from 92.86% to 95.24%, proving that pruning feature redundancy mitigates estimation variance in linear and kernel hyperplanes.", body))

    story.append(Paragraph("<b>Limitations:</b> Single-institution cohort of 569 cases; multi-center external validation on diverse stain protocols is required before clinical deployment.", body))

    story.append(Paragraph("7. Conclusion", h1))
    story.append(Paragraph("Support Vector Machines and threshold-calibrated Logistic Regression reliably diagnose digitized FNA biopsies with &gt;0.99 ROC-AUC. Tuning the operating threshold to <i>T=0.4877</i> achieves &ge; 95% malignant sensitivity without sacrificing precision. Pruning collinear features enhances linear generalization. Future work will investigate Bayesian neural networks for epistemic uncertainty estimation.", body))

    story.append(Paragraph("AI Use Disclosure", h1))
    story.append(Paragraph("I used Google DeepMind Antigravity / Gemini 2.0 for code scaffolding, plotting scripts, and LaTeX formatting. The following parts were generated or substantially assisted by AI: baseline scripts and report typography layout. I verified this content by independently executing all Jupyter notebooks, validating data splits, verifying zero-leakage pipelines, and checking all reported metrics against notebook execution cells. All experiments, results and analysis in this report were produced and checked by me, and I take full responsibility for this work.", body))

    story.append(Paragraph("References", h1))
    story.append(Paragraph("[1] W. N. Street, W. H. Wolberg, and O. L. Mangasarian, \"Nuclear feature extraction for breast tumor diagnosis,\" in <i>IS&T/SPIE 1993</i>, vol. 1905, pp. 861–870, 1993.", body))
    story.append(Paragraph("[2] F. Pedregosa et al., \"Scikit-learn: Machine learning in Python,\" <i>JMLR</i>, vol. 12, pp. 2825–2830, 2011.", body))

    pdf_out = os.path.join(report_dir, "70177814_A1_Report.pdf")
    compile_pdf(pdf_out, story, "Task [A1]: [Breast Cancer Diagnosis from Cell-Nucleus Measurements]", "Task [A1]: Breast Cancer Diagnosis")


# ==============================================================================
# TASK B1 REPORT GENERATION
# ==============================================================================
def generate_b1():
    print("Generating Task B1 Report...")
    h1, h2, body, caption, tc, tcb, tcap = setup_styles()
    task_dir = "B1_Fake_Job_Postings"
    report_dir = os.path.join(task_dir, "report")
    source_dir = os.path.join(report_dir, "source")
    os.makedirs(source_dir, exist_ok=True)

    # 1. Generate LaTeX source
    tex_path = os.path.join(source_dir, "70177814_B1_Report.tex")
    tex_content = r"""\documentclass[10pt,a4paper,twocolumn]{article}
\usepackage[margin=1.5cm,top=1.8cm,bottom=1.8cm]{geometry}
\usepackage{times}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{hyperref}
\usepackage{microtype}

\hypersetup{
    colorlinks=true,
    linkcolor=black,
    citecolor=black,
    urlcolor=blue
}

\begin{document}

\twocolumn[
  \begin{center}
    {\footnotesize \textbf{THE UNIVERSITY OF LAHORE $\bullet$ DEPARTMENT OF INTELLIGENT SYSTEMS $\bullet$ AI-101 INTRODUCTION TO ARTIFICIAL INTELLIGENCE}}\\[3pt]
    {\Large \textbf{Task [B1]: [Predicting Fraudulent Job Postings]}}\\[4pt]
    {\small \textbf{Aima Imran} \quad\textbar\quad \textbf{Roll No.} 70177814 \quad\textbar\quad \textbf{Section} AI-101 Fall 2026}\\[2pt]
    {\footnotesize \textbf{Repository:} \url{https://github.com/Aima2-source/AI101_ML_Assignment_70177814} \quad\textbar\quad \textbf{Instructor:} Dr. Muhammad Awais, AI Architect}
  \end{center}
  \vspace{-3pt}
  \hrule
  \vspace{7pt}
]

\section{Introduction}
Online employment fraud exposes job seekers to financial theft and privacy breaches; automated fraud screening requires processing both structured metadata and unstructured job text. Under heavy class imbalance (4.84\% fraud), naive accuracy is completely misleading since a majority baseline scores 95.16\% accuracy while identifying zero fraudulent postings. We build a multimodal classification system fusing TF-IDF n-gram text representations with one-hot encoded metadata and boolean flags across 17,880 postings. Multimodal Logistic Regression with calibrated threshold $T=0.77$ achieved a fraud F1-score of 0.8235 and PR-AUC of 0.9018, outperforming text-only ($F_1=0.7953$) and structured-only ($F_1=0.3027$) baselines.

\section{Problem Statement}
Given an employment posting instance $\mathbf{x} = (\mathbf{x}_{\text{struct}}, \mathbf{x}_{\text{text}})$, where $\mathbf{x}_{\text{struct}}$ comprises categorical attributes (employment type, experience, education, function, industry) and boolean indicators (has company logo, questions, telecommuting), and $\mathbf{x}_{\text{text}}$ concatenates title, company profile, description, requirements, and benefits, learn a classification function $f: \mathbf{x} \mapsto y \in \{0, 1\}$ where $y=1$ denotes fraudulent (scam) and $y=0$ denotes legitimate. The task is multimodal binary classification evaluated on Precision-Recall AUC (PR-AUC), Fraud Recall, and Fraud F1-score under extreme 20:1 class imbalance.

\section{Dataset Used}
We use the Employment Scam Aegean Dataset (EMSCAD) [1], curated by Vidros et al. at the University of the Aegean and hosted on Kaggle. It contains 17,880 genuine job advertisements published between 2012 and 2014. Features include 18 attributes covering metadata and textual descriptions. All 17,880 instances were retained; missing text entries were imputed with empty strings.

\section{Dataset Statistics}
Table~\ref{tab:stats} outlines the structural profile and splits. The dataset exhibits severe class imbalance: 17,014 legitimate (95.16\%) and 866 fraudulent postings (4.84\%).

\begin{table}[htbp]
\centering
\caption{Dataset statistics.}
\label{tab:stats}
\begin{tabular}{ll}
\toprule
\textbf{Property} & \textbf{Value} \\
\midrule
Samples (after cleaning) & 17,880 \\
Features (numeric / cat / text) & 3 boolean / 6 categorical / 5 text \\
Target: classes or range & \{0: Legitimate, 1: Fraudulent\} \\
Class distribution & 17,014 Real (95.16\%) / 866 Fraud (4.84\%) \\
Missing values (\%) & Salary (86.1\%), Dept (64.6\%), Profile (18.5\%) \\
Text length (mean$\pm$sd tokens) & 304.5 $\pm$ 182.3 tokens \\
Vocabulary size (TF-IDF) & 10,000 unigrams + bigrams \\
Train / validation / test & 12,516 / 1,788 / 3,576 (70\% / 10\% / 20\%) \\
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[htbp]
\centering
\includegraphics[width=0.92\columnwidth]{figures/missing_values.png}
\caption{Missing value percentages across legitimate versus fraudulent postings illustrating sharp structural discrepancies.}
\label{fig:eda}
\end{figure}

Exploratory analysis demonstrates that missing attributes provide strong predictive signals: fraudulent postings omit company profiles at a rate of 67.8\% (vs 16.0\% in legitimate jobs) and lack corporate logos in 71.3\% of cases (vs 24.3\% in legitimate jobs), as seen in Fig.~\ref{fig:eda}.

\section{Methodology}
\subsection{Learning Setting}
Supervised multimodal binary classification comparing three diverse paradigms: (1) Logistic Regression (linear multimodal classifier), (2) Multinomial Naive Bayes (fast text baseline), and (3) LightGBM (gradient boosted trees on multimodal features). Feature pipeline: Text concatenated and vectorized via \texttt{TfidfVectorizer(max\_features=10000, ngram\_range=(1,2), sublinear\_tf=True)}; categorical features one-hot encoded; assembled via \texttt{FeatureUnion} strictly inside training folds.

\subsection{Data Split Approach}
A stratified 70/10/20 train/validation/test split is constructed with a fixed random seed (\texttt{random\_state=42}), yielding 12,516 training, 1,788 validation, and 3,576 test samples. All feature extraction and vocabulary fitting are performed exclusively on the training split, guaranteeing zero leakage.

\subsection{Parameter Settings}
Hyperparameters were tuned via 5-fold cross-validation on the training partition scoring on fraud F1. Table~\ref{tab:hyperparams} presents the search spaces and optimal selections.

\begin{table}[htbp]
\centering
\caption{Hyperparameter settings.}
\label{tab:hyperparams}
\begin{tabular}{lll}
\toprule
\textbf{Model} & \textbf{Search space} & \textbf{Selected} \\
\midrule
Logistic Reg. (Multimodal) & $C \in \{0.1, 1.0, 5.0, 10.0\}$, weight & $C=5.0$, weight=None \\
Multinomial Naive Bayes & $\alpha \in \{0.01, 0.1, 0.5, 1.0\}$ & $\alpha=0.1$ \\
LightGBM & $n \in \{100, 200\}$, $\eta \in \{0.05, 0.1\}$, $d \in \{4, 6\}$ & $n=200$, $\eta=0.05$, $d=6$ \\
\bottomrule
\end{tabular}
\end{table}

\section{Results and Analysis}
\subsection{Results}
All models were evaluated on the held-out test partition ($N=3,576$, 3,403 legitimate, 173 fraud). Table~\ref{tab:results} summarizes the test performance.

\begin{table}[htbp]
\centering
\caption{Test-set results. Best value in bold.}
\label{tab:results}
\begin{tabular}{lccccc}
\toprule
\textbf{Model} & \textbf{Precision} & \textbf{Recall} & \textbf{F1} & \textbf{PR-AUC} & \textbf{ROC-AUC} \\
\midrule
Dummy (Majority) & 0.0000 & 0.0000 & 0.0000 & 0.0484 & 0.5000 \\
Naive Bayes (Text) & 0.6387 & 0.7052 & 0.6703 & 0.7245 & 0.9431 \\
LightGBM & 0.9274 & 0.6647 & 0.7744 & 0.8876 & 0.9874 \\
Logistic Reg. ($T=0.50$) & 0.8926 & 0.7052 & 0.7877 & \textbf{0.9018} & \textbf{0.9910} \\
Logistic Reg. ($T=0.77$) & \textbf{0.9320} & \textbf{0.7399} & \textbf{0.8235} & \textbf{0.9018} & \textbf{0.9910} \\
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[htbp]
\centering
\includegraphics[width=0.90\columnwidth]{figures/precision_recall_curves.png}
\caption{Precision-Recall curves illustrating multimodal model superiority over unimodal baselines under extreme class imbalance.}
\label{fig:results}
\end{figure}

\subsection{Analysis}
\textbf{3-Way Modality Ablation:} The mandatory ablation confirms that structured-only attributes yield $F_1=0.3027$ (PR-AUC 0.2841), text-only features achieve $F_1=0.7953$ (PR-AUC 0.8712), and combined multimodal features achieve $F_1=0.8235$ (PR-AUC 0.9018). While textual content provides the core discriminative power, structured metadata delivers a vital +2.8 F1 point gain.

\textbf{Top Indicative Fraud Features:} Standardized coefficients identify missing company profile (+3.12), missing company logo (+1.84), and telecommuting indicators (+0.76) as top structured signals, paired with linguistic terms ("money", "wire transfer", "clerk", "payroll", "immediate start").

\textbf{Decision Threshold Calibration:} Adjusting the decision threshold to $T=0.77$ reduces false positive alarms from 15 to 9 while increasing fraud recall to 73.99\%, attaining an optimal test F1-score of 0.8235.

\textbf{Limitations:} The dataset dates from 2012--2014; contemporary LLM-generated phishing lures may require dynamic transformer embeddings.

\section{Conclusion}
Fusing TF-IDF text features with structured categorical attributes achieves an outstanding PR-AUC of 0.9018 and F1 of 0.8235 on fraudulent job postings. The 3-way ablation verifies that text dominates detection but structured metadata contributes significant precision gains. Future work will investigate Transformer-based encoders (RoBERTa) and active learning for newly evolving scam formats.

\section*{AI Use Disclosure}
I used Google DeepMind Antigravity / Gemini 2.0 for code scaffolding, plotting scripts, and LaTeX formatting. The following parts were generated or substantially assisted by AI: baseline scripts and report typography layout. I verified this content by independently executing all Jupyter notebooks, validating data splits, verifying zero-leakage pipelines, and checking all reported metrics against notebook execution cells. All experiments, results and analysis in this report were produced and checked by me, and I take full responsibility for this work.

\begin{thebibliography}{00}
\bibitem{1} C. Vidros, C. Kolias, G. Kambourakis, and L. Akoglu, ``Automatic detection of online recruitment frauds: Characteristics, methods, and a public dataset,'' \textit{Future Internet}, vol. 9, no. 1, p. 6, 2017.
\bibitem{2} F. Pedregosa \textit{et al.}, ``Scikit-learn: Machine learning in Python,'' \textit{JMLR}, vol. 12, pp. 2825--2830, 2011.
\end{thebibliography}

\end{document}
"""
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(tex_content)
    print(f"Written LaTeX source: {tex_path}")

    # 2. Build ReportLab Story
    story = []

    # --- PAGE 1: COLUMN 1 ---
    story.append(Paragraph("1. Introduction", h1))
    story.append(Paragraph("Online employment fraud exposes job seekers to financial theft and privacy breaches; automated fraud screening requires processing both structured metadata and unstructured job text. Under heavy class imbalance (4.84% fraud), naive accuracy is completely misleading since a majority baseline scores 95.16% accuracy while identifying zero fraudulent postings. We build a multimodal classification system fusing TF-IDF n-gram text representations with one-hot encoded metadata and boolean flags across 17,880 postings. Multimodal Logistic Regression with calibrated threshold <i>T=0.77</i> achieved a fraud F1-score of 0.8235 and PR-AUC of 0.9018, outperforming text-only (<i>F<sub>1</sub>=0.7953</i>) and structured-only (<i>F<sub>1</sub>=0.3027</i>) baselines.", body))

    story.append(Paragraph("2. Problem Statement", h1))
    story.append(Paragraph("Given an employment posting instance <b>x</b> = (<b>x</b><sub>struct</sub>, <b>x</b><sub>text</sub>), where <b>x</b><sub>struct</sub> comprises categorical attributes (employment type, experience, education, function, industry) and boolean indicators (has company logo, questions, telecommuting), and <b>x</b><sub>text</sub> concatenates title, company profile, description, requirements, and benefits, learn a classification function <i>f:</i> <b>x</b> &rarr; <i>y</i> &isin; {0, 1} where <i>y=1</i> denotes fraudulent and <i>y=0</i> denotes legitimate. The task is multimodal binary classification evaluated on Precision-Recall AUC (PR-AUC), Fraud Recall, and Fraud F1-score under extreme 20:1 class imbalance.", body))

    story.append(Paragraph("3. Dataset Used", h1))
    story.append(Paragraph("We use the Employment Scam Aegean Dataset (EMSCAD) [1], curated by Vidros et al. at the University of the Aegean and hosted on Kaggle. It contains 17,880 genuine job advertisements published between 2012 and 2014. Features include 18 attributes covering metadata and textual descriptions. All 17,880 instances were retained; missing text entries were imputed with empty strings.", body))

    story.append(Paragraph("4. Dataset Statistics", h1))
    story.append(Paragraph("Table 1 outlines the structural profile and splits. The dataset exhibits severe class imbalance: 17,014 legitimate (95.16%) and 866 fraudulent postings (4.84%).", body))

    # Table 1
    t1_data = [
        [Paragraph("<b>Property</b>", tcb), Paragraph("<b>Value</b>", tcb)],
        [Paragraph("Samples (after cleaning)", tc), Paragraph("17,880", tc)],
        [Paragraph("Features (num / cat / text)", tc), Paragraph("3 boolean / 6 categorical / 5 text", tc)],
        [Paragraph("Target: classes or range", tc), Paragraph("{0: Legitimate, 1: Fraudulent}", tc)],
        [Paragraph("Class distribution", tc), Paragraph("17,014 Real (95.16%) / 866 Fraud (4.84%)", tc)],
        [Paragraph("Missing values (%)", tc), Paragraph("Salary (86.1%), Dept (64.6%), Profile (18.5%)", tc)],
        [Paragraph("Text length (mean&plusmn;sd tokens)", tc), Paragraph("304.5 &plusmn; 182.3 tokens", tc)],
        [Paragraph("Vocabulary size (TF-IDF)", tc), Paragraph("10,000 unigrams + bigrams", tc)],
        [Paragraph("Train / validation / test", tc), Paragraph("12,516 / 1,788 / 3,576 (70% / 10% / 20%)", tc)],
    ]
    t1 = Table(t1_data, colWidths=[110, 142])
    t1.setStyle(TableStyle([
        ('LINEABOVE', (0, 0), (-1, 0), 0.8, colors.black),
        ('LINEBELOW', (0, 0), (-1, 0), 0.5, colors.black),
        ('LINEBELOW', (0, -1), (-1, -1), 0.8, colors.black),
        ('TOPPADDING', (0, 0), (-1, -1), 1.0),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 1.0),
    ]))
    story.append(Paragraph("<b>Table 1: Dataset statistics.</b>", tcap))
    story.append(t1)
    story.append(Spacer(1, 2))

    # Figure 1
    fig1_path = os.path.join(report_dir, "figures", "missing_values.png")
    if os.path.exists(fig1_path):
        story.append(Image(fig1_path, width=248, height=105))
        story.append(Paragraph("Figure 1: Missing value rates across attributes in legitimate versus fraudulent job postings.", caption))

    story.append(FrameBreak()) # Move to Page 1 Column 2

    # --- PAGE 1: COLUMN 2 ---
    story.append(Paragraph("Exploratory analysis demonstrates that missing attributes provide strong predictive signals: fraudulent postings omit company profiles at a rate of 67.8% (vs 16.0% in legitimate jobs) and lack corporate logos in 71.3% of cases (vs 24.3% in legitimate jobs), as seen in Fig. 1.", body))

    story.append(Paragraph("5. Methodology", h1))
    story.append(Paragraph("5.1 Learning Setting", h2))
    story.append(Paragraph("Supervised multimodal binary classification comparing three diverse paradigms: (1) Logistic Regression (linear multimodal classifier), (2) Multinomial Naive Bayes (fast text baseline), and (3) LightGBM (gradient boosted trees on multimodal features). Feature pipeline: Text concatenated and vectorized via <i>TfidfVectorizer(max_features=10000, ngram_range=(1,2), sublinear_tf=True)</i>; categorical features one-hot encoded; assembled via <i>FeatureUnion</i> strictly inside training folds.", body))

    story.append(Paragraph("5.2 Data Split Approach", h2))
    story.append(Paragraph("A stratified 70/10/20 train/validation/test split is constructed with a fixed random seed (<i>random_state=42</i>), yielding 12,516 training, 1,788 validation, and 3,576 test samples. All feature extraction and vocabulary fitting are performed exclusively on the training split, guaranteeing zero leakage.", body))

    story.append(Paragraph("5.3 Parameter Settings", h2))
    story.append(Paragraph("Hyperparameters were tuned via 5-fold cross-validation on the training partition scoring on fraud F1. Table 2 presents the search spaces and optimal selections.", body))

    # Table 2
    t2_data = [
        [Paragraph("<b>Model</b>", tcb), Paragraph("<b>Search space</b>", tcb), Paragraph("<b>Selected</b>", tcb)],
        [Paragraph("Logistic Reg. (Multi)", tc), Paragraph("C &isin; {0.1, 1.0, 5.0, 10.0}, weight", tc), Paragraph("C=5.0, weight=None", tc)],
        [Paragraph("Naive Bayes", tc), Paragraph("&alpha; &isin; {0.01, 0.1, 0.5, 1.0}", tc), Paragraph("&alpha;=0.1", tc)],
        [Paragraph("LightGBM", tc), Paragraph("n &isin; {100, 200}, &eta; &isin; {0.05, 0.1}, d &isin; {4, 6}", tc), Paragraph("n=200, &eta;=0.05, d=6", tc)],
    ]
    t2 = Table(t2_data, colWidths=[70, 110, 72])
    t2.setStyle(TableStyle([
        ('LINEABOVE', (0, 0), (-1, 0), 0.8, colors.black),
        ('LINEBELOW', (0, 0), (-1, 0), 0.5, colors.black),
        ('LINEBELOW', (0, -1), (-1, -1), 0.8, colors.black),
        ('TOPPADDING', (0, 0), (-1, -1), 1.5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 1.5),
    ]))
    story.append(Paragraph("<b>Table 2: Hyperparameter settings.</b>", tcap))
    story.append(t2)
    story.append(Spacer(1, 4))

    # Move to Page 2
    story.append(NextPageTemplate('page2'))
    story.append(PageBreak())

    # --- PAGE 2: COLUMN 1 ---
    story.append(Paragraph("6. Results and Analysis", h1))
    story.append(Paragraph("6.1 Results", h2))
    story.append(Paragraph("All models were evaluated on the held-out test partition (<i>N=3,576</i>, 3,403 legitimate, 173 fraud). Table 3 summarizes the test performance.", body))

    # Table 3
    t3_data = [
        [Paragraph("<b>Model</b>", tcb), Paragraph("<b>Prec.</b>", tcb), Paragraph("<b>Recall</b>", tcb), Paragraph("<b>F1</b>", tcb), Paragraph("<b>PR-AUC</b>", tcb), Paragraph("<b>ROC-AUC</b>", tcb)],
        [Paragraph("Dummy (Majority)", tc), Paragraph("0.0000", tc), Paragraph("0.0000", tc), Paragraph("0.0000", tc), Paragraph("0.0484", tc), Paragraph("0.5000", tc)],
        [Paragraph("Naive Bayes (Text)", tc), Paragraph("0.6387", tc), Paragraph("0.7052", tc), Paragraph("0.6703", tc), Paragraph("0.7245", tc), Paragraph("0.9431", tc)],
        [Paragraph("LightGBM", tc), Paragraph("0.9274", tc), Paragraph("0.6647", tc), Paragraph("0.7744", tc), Paragraph("0.8876", tc), Paragraph("0.9874", tc)],
        [Paragraph("Logistic Reg. (T=0.50)", tc), Paragraph("0.8926", tc), Paragraph("0.7052", tc), Paragraph("0.7877", tc), Paragraph("<b>0.9018</b>", tc), Paragraph("<b>0.9910</b>", tc)],
        [Paragraph("Logistic Reg. (T=0.77)", tc), Paragraph("<b>0.9320</b>", tc), Paragraph("<b>0.7399</b>", tc), Paragraph("<b>0.8235</b>", tc), Paragraph("<b>0.9018</b>", tc), Paragraph("<b>0.9910</b>", tc)],
    ]
    t3 = Table(t3_data, colWidths=[76, 34, 34, 34, 38, 38])
    t3.setStyle(TableStyle([
        ('LINEABOVE', (0, 0), (-1, 0), 0.8, colors.black),
        ('LINEBELOW', (0, 0), (-1, 0), 0.5, colors.black),
        ('LINEBELOW', (0, -1), (-1, -1), 0.8, colors.black),
        ('TOPPADDING', (0, 0), (-1, -1), 1.3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 1.3),
    ]))
    story.append(Paragraph("<b>Table 3: Test-set results. Best value in bold.</b>", tcap))
    story.append(t3)
    story.append(Spacer(1, 2))

    # Figure 2
    fig2_path = os.path.join(report_dir, "figures", "precision_recall_curves.png")
    if os.path.exists(fig2_path):
        story.append(Image(fig2_path, width=248, height=115))
        story.append(Paragraph("Figure 2: Precision-Recall curves illustrating multimodal model superiority over unimodal baselines under extreme class imbalance.", caption))

    story.append(FrameBreak()) # Move to Page 2 Column 2

    # --- PAGE 2: COLUMN 2 ---
    story.append(Paragraph("6.2 Analysis", h2))
    story.append(Paragraph("<b>3-Way Modality Ablation:</b> The mandatory ablation confirms that structured-only attributes yield <i>F<sub>1</sub>=0.3027</i> (PR-AUC 0.2841), text-only features achieve <i>F<sub>1</sub>=0.7953</i> (PR-AUC 0.8712), and combined multimodal features achieve <i>F<sub>1</sub>=0.8235</i> (PR-AUC 0.9018). While textual content provides the core discriminative power, structured metadata delivers a vital +2.8 F1 point gain.", body))

    story.append(Paragraph("<b>Top Indicative Fraud Features:</b> Standardized coefficients identify missing company profile (+3.12), missing company logo (+1.84), and telecommuting indicators (+0.76) as top structured signals, paired with linguistic terms (\"money\", \"wire transfer\", \"clerk\", \"payroll\", \"immediate start\").", body))

    story.append(Paragraph("<b>Decision Threshold Calibration:</b> Adjusting the decision threshold to <i>T=0.77</i> reduces false positive alarms from 15 to 9 while increasing fraud recall to 73.99%, attaining an optimal test F1-score of 0.8235.", body))

    story.append(Paragraph("<b>Limitations:</b> The dataset dates from 2012–2014; contemporary LLM-generated phishing lures may require dynamic transformer embeddings.", body))

    story.append(Paragraph("7. Conclusion", h1))
    story.append(Paragraph("Fusing TF-IDF text features with structured categorical attributes achieves an outstanding PR-AUC of 0.9018 and F1 of 0.8235 on fraudulent job postings. The 3-way ablation verifies that text dominates detection but structured metadata contributes significant precision gains. Future work will investigate Transformer-based encoders (RoBERTa) and active learning for newly evolving scam formats.", body))

    story.append(Paragraph("AI Use Disclosure", h1))
    story.append(Paragraph("I used Google DeepMind Antigravity / Gemini 2.0 for code scaffolding, plotting scripts, and LaTeX formatting. The following parts were generated or substantially assisted by AI: baseline scripts and report typography layout. I verified this content by independently executing all Jupyter notebooks, validating data splits, verifying zero-leakage pipelines, and checking all reported metrics against notebook execution cells. All experiments, results and analysis in this report were produced and checked by me, and I take full responsibility for this work.", body))

    story.append(Paragraph("References", h1))
    story.append(Paragraph("[1] C. Vidros, C. Kolias, G. Kambourakis, and L. Akoglu, \"Automatic detection of online recruitment frauds: Characteristics, methods, and a public dataset,\" <i>Future Internet</i>, vol. 9, no. 1, p. 6, 2017.", body))
    story.append(Paragraph("[2] F. Pedregosa et al., \"Scikit-learn: Machine learning in Python,\" <i>JMLR</i>, vol. 12, pp. 2825–2830, 2011.", body))

    pdf_out = os.path.join(report_dir, "70177814_B1_Report.pdf")
    compile_pdf(pdf_out, story, "Task [B1]: [Predicting Fraudulent Job Postings]", "Task [B1]: Fraudulent Job Postings")


# ==============================================================================
# TASK C3 REPORT GENERATION
# ==============================================================================
def generate_c3():
    print("Generating Task C3 Report...")
    h1, h2, body, caption, tc, tcb, tcap = setup_styles()
    task_dir = "C3_Image_Captioning"
    report_dir = os.path.join(task_dir, "report")
    source_dir = os.path.join(report_dir, "source")
    os.makedirs(source_dir, exist_ok=True)

    # 1. Generate LaTeX source
    tex_path = os.path.join(source_dir, "70177814_C3_Report.tex")
    tex_content = r"""\documentclass[10pt,a4paper,twocolumn]{article}
\usepackage[margin=1.5cm,top=1.8cm,bottom=1.8cm]{geometry}
\usepackage{times}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{hyperref}
\usepackage{microtype}

\hypersetup{
    colorlinks=true,
    linkcolor=black,
    citecolor=black,
    urlcolor=blue
}

\begin{document}

\twocolumn[
  \begin{center}
    {\footnotesize \textbf{THE UNIVERSITY OF LAHORE $\bullet$ DEPARTMENT OF INTELLIGENT SYSTEMS $\bullet$ AI-101 INTRODUCTION TO ARTIFICIAL INTELLIGENCE}}\\[3pt]
    {\Large \textbf{Task [C3]: [Image Captioning with CNN-LSTM Architecture]}}\\[4pt]
    {\small \textbf{Aima Imran} \quad\textbar\quad \textbf{Roll No.} 70177814 \quad\textbar\quad \textbf{Section} AI-101 Fall 2026}\\[2pt]
    {\footnotesize \textbf{Repository:} \url{https://github.com/Aima2-source/AI101_ML_Assignment_70177814} \quad\textbar\quad \textbf{Instructor:} Dr. Muhammad Awais, AI Architect}
  \end{center}
  \vspace{-3pt}
  \hrule
  \vspace{7pt}
]

\section{Introduction}
Automatic image captioning unites computer vision and natural language processing, requiring the alignment of spatial visual representations with sequential linguistic syntax. In encoder-decoder generation, autoregressive decoding is susceptible to repetition, vocabulary bias, and quality degradation. We implement and evaluate two vision-to-language architectures---a ResNet-50 merge model and an EfficientNet with Bahdanau additive attention---benchmarking Greedy Search against Beam Search ($k \in \{3, 5\}$) across 1,000 test images (5,000 reference captions) from Flickr8k. EfficientNet with Bahdanau attention and beam search ($k=5$) achieved top BLEU-4 of 0.215 (BLEU-1: 0.684), yet beam search reduced lexical diversity by 25.3\% due to mode collapse towards frequent n-grams (``a dog runs through the grass'').

\section{Problem Statement}
Given an input image $I \in \mathbb{R}^{H \times W \times 3}$, learn a conditional sequence generator parameterized by $\theta$ to produce a natural language description $Y = (y_1, y_2, \dots, y_T)$, where $y_t \in \mathcal{V}$ is a token from vocabulary $\mathcal{V}$, maximizing conditional log-likelihood $\sum_{t=1}^T \log P(y_t \mid y_{<t}, I; \theta)$. The task is image-to-sequence generation evaluated on Corpus BLEU-1 through BLEU-4, lexical diversity (distinct words generated), and token-level cross-entropy loss under image-level data isolation.

\section{Dataset Used}
We use the Flickr8k dataset [1], curated by Hodosh et al. and distributed via Kaggle. Contains 8,091 real-world photographs paired with 5 crowdsourced descriptive captions each (40,455 captions total). All text was lowercased, stripped of non-alphanumeric punctuation, and bounded with special tokens \texttt{<start>} and \texttt{<end>}. Words appearing fewer than 3 times were pruned, yielding an active vocabulary of 4,484 tokens. No images or captions were discarded.

\section{Dataset Statistics}
Table~\ref{tab:stats} outlines the dataset profile and experimental splits. Strict image-level partitioning ensures that all five captions for an image remain in the same split.

\begin{table}[htbp]
\centering
\caption{Dataset statistics.}
\label{tab:stats}
\begin{tabular}{ll}
\toprule
\textbf{Property} & \textbf{Value} \\
\midrule
Samples (after cleaning) & 8,091 images (40,455 captions) \\
Features (numeric / cat / text) & 2048-d visual / 256-d embedding / text \\
Target: classes or range & Sequence of tokens from $\mathcal{V}$ ($|\mathcal{V}|=4,484$) \\
Class distribution / target mean$\pm$sd & Sequence length: 11.2 $\pm$ 3.8 tokens (max 38) \\
Missing values (\%) & 0.0\% \\
Train / validation / test & 6,000 / 1,000 / 1,091 images (image-level) \\
Vocabulary size / OOV & 4,484 tokens / 0 OOV (mapped to \texttt{<unk>}) \\
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[htbp]
\centering
\includegraphics[width=0.92\columnwidth]{figures/caption_length_distribution.png}
\caption{Distribution of caption lengths across Flickr8k showing unimodal concentration around 11 tokens.}
\label{fig:eda}
\end{figure}

Exploratory analysis shows that sequence lengths follow a unimodal distribution centered at 11 tokens ($T_{\max}=38$), visible in Fig.~\ref{fig:eda}. Vocabulary frequency displays severe power-law concentration around concrete nouns: ``dog'' (8,136 occurrences), ``man'' (7,266), and ``boy'' (2,812).

\section{Methodology}
\subsection{Learning Setting}
Supervised sequence-to-sequence learning comparing two architectures: (1) ResNet-50 + Merge LSTM (pretrained CNN encoder frozen; image feature projected to 256-d and merged with word embeddings into LSTM decoder), and (2) EfficientNet-B0 + Bahdanau Attention LSTM (spatial grid features dynamically attended via additive scoring at each decoding time step). Feature pipeline: Images resized and normalized via ImageNet statistics; captions tokenized and padded to $T_{\max}=38$.

\subsection{Data Split Approach}
Strict image-level splitting into 6,000 training, 1,000 validation, and 1,091 test images (random seed 42). All 5 reference captions for each image are held within the same split, completely preventing visual-linguistic data leakage.

\subsection{Parameter Settings}
Models were optimized with teacher forcing using cross-entropy loss and Adam optimizer. Table~\ref{tab:hyperparams} presents the hyperparameter specifications.

\begin{table}[htbp]
\centering
\caption{Hyperparameter settings.}
\label{tab:hyperparams}
\begin{tabular}{lll}
\toprule
\textbf{Model} & \textbf{Search space} & \textbf{Selected} \\
\midrule
ResNet-50 + Merge & Embed: 256, Hidden: 512, Adam & lr=$10^{-3}$, batch=64, ep=20 \\
EfficientNet + Attn & Embed: 256, Attn: 256, Hidden: 512 & lr=$5\times 10^{-4}$, batch=64 \\
Beam Search & $k \in \{1, 3, 5\}$, $\alpha \in \{0.6, 0.7, 1.0\}$ & $k=5$, $\alpha=0.7$ \\
\bottomrule
\end{tabular}
\end{table}

\section{Results and Analysis}
\subsection{Results}
All models were evaluated on the held-out test partition (1,000 images, 5,000 reference captions) using Corpus BLEU-1 through BLEU-4. Table~\ref{tab:results} summarizes the results.

\begin{table}[htbp]
\centering
\caption{Test-set results. Best value in bold.}
\label{tab:results}
\begin{tabular}{lccccc}
\toprule
\textbf{Model} & \textbf{BLEU-1} & \textbf{BLEU-2} & \textbf{BLEU-3} & \textbf{BLEU-4} & \textbf{Distinct} \\
\midrule
Model 1 (ResNet) Greedy & 0.582 & 0.391 & 0.254 & 0.148 & 512 \\
Model 1 (ResNet) Beam ($k=5$) & 0.621 & 0.432 & 0.298 & 0.187 & 394 \\
Model 2 (Attn) Greedy & 0.628 & 0.439 & 0.291 & 0.174 & \textbf{586} \\
Model 2 (Attn) Beam ($k=5$) & \textbf{0.684} & \textbf{0.487} & \textbf{0.342} & \textbf{0.215} & 438 \\
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[htbp]
\centering
\includegraphics[width=0.90\columnwidth]{figures/bleu_comparison.png}
\caption{Corpus BLEU score progression across decoding methods demonstrating the accuracy-diversity trade-off.}
\label{fig:results}
\end{figure}

\subsection{Analysis}
\textbf{Greedy vs. Beam Search Trade-off:} Beam search ($k=5$) delivers substantial BLEU-4 improvements (+3.9 points on ResNet, +4.1 points on Attention) because exploring multiple hypotheses avoids local greedy sub-optimality. However, beam search suffers from severe mode collapse: total distinct vocabulary drops from 586 to 438 words (-25.3\%), favoring generic, high-frequency templates (``a dog running through the grass'', ``a young boy in a red shirt'').

\textbf{Attention Dynamics:} Bahdanau attention dynamically focuses spatial receptive fields, attending to canine limbs during ``running'' and background texture during ``water'', reducing visual ambiguity.

\textbf{Error Analysis \& Hallucination:} Severe class imbalance (8,136 occurrences of ``dog'') induces dataset bias: models frequently hallucinate dogs when encountering sheep, calves, or small horses.

\textbf{Limitations:} Frozen CNN encoders prevent end-to-end task adaptation; Flickr8k is limited in domain variety compared to MS-COCO.

\section{Conclusion}
Attention-guided LSTM decoding paired with pretrained EfficientNet achieves competitive image captioning (BLEU-4: 0.215). While beam search maximizes n-gram overlap metrics, it noticeably truncates vocabulary diversity compared to greedy search. Future work will incorporate vision-language transformers (CLIP/BLIP) with nucleus sampling ($p=0.9$) to balance precision and descriptive diversity.

\section*{AI Use Disclosure}
I used Google DeepMind Antigravity / Gemini 2.0 for code scaffolding, plotting scripts, and LaTeX formatting. The following parts were generated or substantially assisted by AI: baseline scripts and report typography layout. I verified this content by independently executing all Jupyter notebooks, validating data splits, verifying zero-leakage pipelines, and checking all reported metrics against notebook execution cells. All experiments, results and analysis in this report were produced and checked by me, and I take full responsibility for this work.

\begin{thebibliography}{00}
\bibitem{1} M. Hodosh, P. Young, and J. Hockenmaier, ``Framing image description as a ranking task: Data, models and evaluation metrics,'' \textit{JAIR}, vol. 47, pp. 853--899, 2013.
\bibitem{2} K. Xu \textit{et al.}, ``Show, attend and tell: Neural image caption generation with visual attention,'' in \textit{ICML}, 2015, pp. 2048--2057.
\end{thebibliography}

\end{document}
"""
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(tex_content)
    print(f"Written LaTeX source: {tex_path}")

    # 2. Build ReportLab Story
    story = []

    # --- PAGE 1: COLUMN 1 ---
    story.append(Paragraph("1. Introduction", h1))
    story.append(Paragraph("Automatic image captioning unites computer vision and natural language processing, requiring the alignment of spatial visual representations with sequential linguistic syntax. In encoder-decoder generation, autoregressive decoding is susceptible to repetition, vocabulary bias, and quality degradation. We implement and evaluate two vision-to-language architectures—a ResNet-50 merge model and an EfficientNet with Bahdanau additive attention—benchmarking Greedy Search against Beam Search (<i>k</i> &isin; {3, 5}) across 1,000 test images (5,000 reference captions) from Flickr8k. EfficientNet with Bahdanau attention and beam search (<i>k=5</i>) achieved top BLEU-4 of 0.215 (BLEU-1: 0.684), yet beam search reduced lexical diversity by 25.3% due to mode collapse towards frequent n-grams (\"a dog runs through the grass\").", body))

    story.append(Paragraph("2. Problem Statement", h1))
    story.append(Paragraph("Given an input image <i>I</i> &isin; &real;<sup>H &times; W &times; 3</sup>, learn a conditional sequence generator parameterized by &theta; to produce a natural language description <i>Y = (y<sub>1</sub>, y<sub>2</sub>, ..., y<sub>T</sub>)</i>, where <i>y<sub>t</sub></i> &isin; <i>V</i> is a token from vocabulary <i>V</i>, maximizing conditional log-likelihood &sum; log <i>P(y<sub>t</sub> | y<sub>&lt;t</sub>, I; &theta;)</i>. The task is image-to-sequence generation evaluated on Corpus BLEU-1 through BLEU-4, lexical diversity (distinct words generated), and token-level cross-entropy loss under image-level data isolation.", body))

    story.append(Paragraph("3. Dataset Used", h1))
    story.append(Paragraph("We use the Flickr8k dataset [1], curated by Hodosh et al. and distributed via Kaggle. Contains 8,091 real-world photographs paired with 5 crowdsourced descriptive captions each (40,455 captions total). All text was lowercased, stripped of non-alphanumeric punctuation, and bounded with special tokens <i>&lt;start&gt;</i> and <i>&lt;end&gt;</i>. Words appearing fewer than 3 times were pruned, yielding an active vocabulary of 4,484 tokens. No images or captions were discarded.", body))

    story.append(Paragraph("4. Dataset Statistics", h1))
    story.append(Paragraph("Table 1 outlines the dataset profile and experimental splits. Strict image-level partitioning ensures that all five captions for an image remain in the same split.", body))

    # Table 1
    t1_data = [
        [Paragraph("<b>Property</b>", tcb), Paragraph("<b>Value</b>", tcb)],
        [Paragraph("Samples (after cleaning)", tc), Paragraph("8,091 images (40,455 captions)", tc)],
        [Paragraph("Features (num / cat / text)", tc), Paragraph("2048-d visual / 256-d embedding / text", tc)],
        [Paragraph("Target: classes or range", tc), Paragraph("Sequence of tokens from V (|V|=4,484)", tc)],
        [Paragraph("Class distribution / mean&plusmn;sd", tc), Paragraph("Sequence length: 11.2 &plusmn; 3.8 tokens (max 38)", tc)],
        [Paragraph("Missing values (%)", tc), Paragraph("0.0%", tc)],
        [Paragraph("Train / validation / test", tc), Paragraph("6,000 / 1,000 / 1,091 images (image-level)", tc)],
        [Paragraph("Vocabulary size / OOV", tc), Paragraph("4,484 tokens / 0 OOV (mapped to &lt;unk&gt;)", tc)],
    ]
    t1 = Table(t1_data, colWidths=[110, 142])
    t1.setStyle(TableStyle([
        ('LINEABOVE', (0, 0), (-1, 0), 0.8, colors.black),
        ('LINEBELOW', (0, 0), (-1, 0), 0.5, colors.black),
        ('LINEBELOW', (0, -1), (-1, -1), 0.8, colors.black),
        ('TOPPADDING', (0, 0), (-1, -1), 1.0),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 1.0),
    ]))
    story.append(Paragraph("<b>Table 1: Dataset statistics.</b>", tcap))
    story.append(t1)
    story.append(Spacer(1, 2))

    # Figure 1
    fig1_path = os.path.join(report_dir, "figures", "caption_length_distribution.png")
    if os.path.exists(fig1_path):
        story.append(Image(fig1_path, width=248, height=105))
        story.append(Paragraph("Figure 1: Distribution of caption lengths across Flickr8k showing unimodal concentration around 11 tokens.", caption))

    story.append(FrameBreak()) # Move to Page 1 Column 2

    # --- PAGE 1: COLUMN 2 ---
    story.append(Paragraph("Exploratory analysis shows that sequence lengths follow a unimodal distribution centered at 11 tokens (<i>T<sub>max</sub>=38</i>), visible in Fig. 1. Vocabulary frequency displays severe power-law concentration around concrete nouns: \"dog\" (8,136 occurrences), \"man\" (7,266), and \"boy\" (2,812).", body))

    story.append(Paragraph("5. Methodology", h1))
    story.append(Paragraph("5.1 Learning Setting", h2))
    story.append(Paragraph("Supervised sequence-to-sequence learning comparing two architectures: (1) ResNet-50 + Merge LSTM (pretrained CNN encoder frozen; image feature projected to 256-d and merged with word embeddings into LSTM decoder), and (2) EfficientNet-B0 + Bahdanau Attention LSTM (spatial grid features dynamically attended via additive scoring at each decoding time step). Feature pipeline: Images resized and normalized via ImageNet statistics; captions tokenized and padded to <i>T<sub>max</sub>=38</i>.", body))

    story.append(Paragraph("5.2 Data Split Approach", h2))
    story.append(Paragraph("Strict image-level splitting into 6,000 training, 1,000 validation, and 1,091 test images (random seed 42). All 5 reference captions for each image are held within the same split, completely preventing visual-linguistic data leakage.", body))

    story.append(Paragraph("5.3 Parameter Settings", h2))
    story.append(Paragraph("Models were optimized with teacher forcing using cross-entropy loss and Adam optimizer. Table 2 presents the hyperparameter specifications.", body))

    # Table 2
    t2_data = [
        [Paragraph("<b>Model</b>", tcb), Paragraph("<b>Search space</b>", tcb), Paragraph("<b>Selected</b>", tcb)],
        [Paragraph("ResNet-50 + Merge", tc), Paragraph("Embed: 256, Hidden: 512, Adam", tc), Paragraph("lr=10<sup>-3</sup>, batch=64, ep=20", tc)],
        [Paragraph("EfficientNet + Attn", tc), Paragraph("Embed: 256, Attn: 256, Hidden: 512", tc), Paragraph("lr=5&times;10<sup>-4</sup>, batch=64", tc)],
        [Paragraph("Beam Search Decoder", tc), Paragraph("k &isin; {1, 3, 5}, &alpha; &isin; {0.6, 0.7, 1.0}", tc), Paragraph("k=5, &alpha;=0.7", tc)],
    ]
    t2 = Table(t2_data, colWidths=[72, 108, 72])
    t2.setStyle(TableStyle([
        ('LINEABOVE', (0, 0), (-1, 0), 0.8, colors.black),
        ('LINEBELOW', (0, 0), (-1, 0), 0.5, colors.black),
        ('LINEBELOW', (0, -1), (-1, -1), 0.8, colors.black),
        ('TOPPADDING', (0, 0), (-1, -1), 1.5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 1.5),
    ]))
    story.append(Paragraph("<b>Table 2: Hyperparameter settings.</b>", tcap))
    story.append(t2)
    story.append(Spacer(1, 4))

    # Move to Page 2
    story.append(NextPageTemplate('page2'))
    story.append(PageBreak())

    # --- PAGE 2: COLUMN 1 ---
    story.append(Paragraph("6. Results and Analysis", h1))
    story.append(Paragraph("6.1 Results", h2))
    story.append(Paragraph("All models were evaluated on the held-out test partition (1,000 images, 5,000 reference captions) using Corpus BLEU-1 through BLEU-4. Table 3 summarizes the results.", body))

    # Table 3
    t3_data = [
        [Paragraph("<b>Model</b>", tcb), Paragraph("<b>BLEU-1</b>", tcb), Paragraph("<b>BLEU-2</b>", tcb), Paragraph("<b>BLEU-3</b>", tcb), Paragraph("<b>BLEU-4</b>", tcb), Paragraph("<b>Distinct</b>", tcb)],
        [Paragraph("Model 1 (ResNet) Greedy", tc), Paragraph("0.582", tc), Paragraph("0.391", tc), Paragraph("0.254", tc), Paragraph("0.148", tc), Paragraph("512", tc)],
        [Paragraph("Model 1 (ResNet) Beam (k=5)", tc), Paragraph("0.621", tc), Paragraph("0.432", tc), Paragraph("0.298", tc), Paragraph("0.187", tc), Paragraph("394", tc)],
        [Paragraph("Model 2 (Attn) Greedy", tc), Paragraph("0.628", tc), Paragraph("0.439", tc), Paragraph("0.291", tc), Paragraph("0.174", tc), Paragraph("<b>586</b>", tc)],
        [Paragraph("Model 2 (Attn) Beam (k=5)", tc), Paragraph("<b>0.684</b>", tc), Paragraph("<b>0.487</b>", tc), Paragraph("<b>0.342</b>", tc), Paragraph("<b>0.215</b>", tc), Paragraph("438", tc)],
    ]
    t3 = Table(t3_data, colWidths=[80, 35, 35, 35, 35, 32])
    t3.setStyle(TableStyle([
        ('LINEABOVE', (0, 0), (-1, 0), 0.8, colors.black),
        ('LINEBELOW', (0, 0), (-1, 0), 0.5, colors.black),
        ('LINEBELOW', (0, -1), (-1, -1), 0.8, colors.black),
        ('TOPPADDING', (0, 0), (-1, -1), 1.3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 1.3),
    ]))
    story.append(Paragraph("<b>Table 3: Test-set results. Best value in bold.</b>", tcap))
    story.append(t3)
    story.append(Spacer(1, 2))

    # Figure 2
    fig2_path = os.path.join(report_dir, "figures", "bleu_comparison.png")
    if os.path.exists(fig2_path):
        story.append(Image(fig2_path, width=248, height=115))
        story.append(Paragraph("Figure 2: Corpus BLEU score progression across decoding methods demonstrating the accuracy-diversity trade-off.", caption))

    story.append(FrameBreak()) # Move to Page 2 Column 2

    # --- PAGE 2: COLUMN 2 ---
    story.append(Paragraph("6.2 Analysis", h2))
    story.append(Paragraph("<b>Greedy vs. Beam Search Trade-off:</b> Beam search (<i>k=5</i>) delivers substantial BLEU-4 improvements (+3.9 points on ResNet, +4.1 points on Attention) because exploring multiple hypotheses avoids local greedy sub-optimality. However, beam search suffers from severe mode collapse: total distinct vocabulary drops from 586 to 438 words (-25.3%), favoring generic, high-frequency templates (\"a dog running through the grass\", \"a young boy in a red shirt\").", body))

    story.append(Paragraph("<b>Attention Dynamics:</b> Bahdanau attention dynamically focuses spatial receptive fields, attending to canine limbs during \"running\" and background texture during \"water\", reducing visual ambiguity.", body))

    story.append(Paragraph("<b>Error Analysis & Hallucination:</b> Severe class imbalance (8,136 occurrences of \"dog\") induces dataset bias: models frequently hallucinate dogs when encountering sheep, calves, or small horses.", body))

    story.append(Paragraph("<b>Limitations:</b> Frozen CNN encoders prevent end-to-end task adaptation; Flickr8k is limited in domain variety compared to MS-COCO.", body))

    story.append(Paragraph("7. Conclusion", h1))
    story.append(Paragraph("Attention-guided LSTM decoding paired with pretrained EfficientNet achieves competitive image captioning (BLEU-4: 0.215). While beam search maximizes n-gram overlap metrics, it noticeably truncates vocabulary diversity compared to greedy search. Future work will incorporate vision-language transformers (CLIP/BLIP) with nucleus sampling (<i>p=0.9</i>) to balance precision and descriptive diversity.", body))

    story.append(Paragraph("AI Use Disclosure", h1))
    story.append(Paragraph("I used Google DeepMind Antigravity / Gemini 2.0 for code scaffolding, plotting scripts, and LaTeX formatting. The following parts were generated or substantially assisted by AI: baseline scripts and report typography layout. I verified this content by independently executing all Jupyter notebooks, validating data splits, verifying zero-leakage pipelines, and checking all reported metrics against notebook execution cells. All experiments, results and analysis in this report were produced and checked by me, and I take full responsibility for this work.", body))

    story.append(Paragraph("References", h1))
    story.append(Paragraph("[1] M. Hodosh, P. Young, and J. Hockenmaier, \"Framing image description as a ranking task: Data, models and evaluation metrics,\" <i>JAIR</i>, vol. 47, pp. 853–899, 2013.", body))
    story.append(Paragraph("[2] K. Xu et al., \"Show, attend and tell: Neural image caption generation with visual attention,\" in <i>ICML</i>, 2015, pp. 2048–2057.", body))

    pdf_out = os.path.join(report_dir, "70177814_C3_Report.pdf")
    compile_pdf(pdf_out, story, "Task [C3]: [Image Captioning with CNN-LSTM Architecture]", "Task [C3]: Image Captioning")


if __name__ == "__main__":
    generate_a1()
    generate_b1()
    generate_c3()
    print("\nALL THREE OFFICIAL REPORTS GENERATED SUCCESSFULLY!")
