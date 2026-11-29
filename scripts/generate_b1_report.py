"""
Generates the IEEE Conference LaTeX source and 2-page double-column PDF for Task B1.
"""

import os
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import inch, cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Table, TableStyle, Image
)
from reportlab.pdfgen import canvas

TASK_DIR = "B1_Fake_Job_Postings"
REPORT_DIR = os.path.join(TASK_DIR, "report")
SOURCE_DIR = os.path.join(REPORT_DIR, "source")
FIG_DIR = os.path.join(REPORT_DIR, "figures")
os.makedirs(SOURCE_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

# 1. Generate LaTeX source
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

\title{Task B1: Fraudulent Job Posting Detection with Mixed Modalities\\
\large Machine Learning on Three Data Modalities --- Pool B: Mixed Modality}

\author{\IEEEauthorblockN{Aima Imran}
\IEEEauthorblockA{\textit{Department of Intelligent Systems} \\
\textit{The University of Lahore}\\
Lahore, Pakistan \\
Roll No: 70177814 \\
GitHub: \url{https://github.com/Aima2-source/ai101-ml-assignment-70177814}}
}

\maketitle

\begin{abstract}
Online employment recruitment fraud (ERF) inflicts devastating financial and identity harm on unsuspecting job applicants. Detecting fake postings requires reconciling mixed modalities: free-text job descriptions and structured tabular metadata. We examine the 17,880-record EMSCAD benchmark characterized by severe class imbalance (4.84\% fraudulent). We develop a multimodal preprocessing pipeline combining TF-IDF word $n$-grams ($1 \le n \le 2$), missingness indicator flags, and one-hot encoded credentials inside a leak-free \texttt{ColumnTransformer}. Evaluating three classifiers over a stratified 70/15/15 split, cost-sensitive Logistic Regression with validation-calibrated decision threshold ($T=0.77$) achieved an outstanding fraud F1-score of 0.8235 and PR-AUC of 0.9018. A mandatory 3-way ablation study demonstrates that combining modalities decisively outperforms either alone, improving F1-score by +2.82 percentage points over text alone and +52.08 points over structured features alone.
\end{abstract}

\begin{IEEEkeywords}
Fraud Detection, Mixed Modalities, Class Imbalance, Text Classification, TF-IDF, Ablation Study, PR-AUC.
\end{IEEEkeywords}

\section{Introduction}
The proliferation of digital employment platforms has facilitated sophisticated recruitment scams. Malicious actors publish deceptive advertisements to harvest sensitive personally identifiable information (PII) or extort advance fees. Evaluating such postings involves both unstructured natural language (job titles, responsibilities, compensation descriptions) and structured tabular metadata (telecommuting flags, company logo availability, required education). Because scam listings constitute under 5\% of all postings, raw classification accuracy is profoundly misleading. This work designs a leak-free multimodal learning framework, applies cost-sensitive balancing, tunes decision thresholds on a held-out validation set, and conducts a rigorous 3-way modality ablation study. Our primary finding reveals that combining structured metadata with text $n$-grams surpasses either single modality, achieving $\text{PR-AUC} = 0.9018$ and an optimal fraud F1-score of 0.8235.

\section{Problem Statement}
Each job advertisement instance $i$ comprises a structured metadata vector $\mathbf{x}_{\text{struct}} \in \mathbb{R}^{36}$ and a natural language text sequence $\mathbf{x}_{\text{text}}$. The ground truth target is binary:
\begin{equation}
y_i \in \{0, 1\}
\end{equation}
where $y_i = 1$ denotes a \textbf{Fraudulent} scam posting and $y_i = 0$ denotes a \textbf{Legitimate} listing.
\begin{itemize}
    \item \textbf{Task Type:} Supervised binary classification under extreme class imbalance.
    \item \textbf{Primary Metrics:} Precision-Recall AUC (PR-AUC) and minority-class F1-score.
    \item \textbf{Imbalance Constraint:} Fraud prevalence is only 4.84\%. A naive baseline predicting all listings as legitimate achieves 95.16\% accuracy while detecting zero frauds.
\end{itemize}

\section{Dataset Used}
We evaluate the \textit{Employment Scam Aegean Dataset (EMSCAD)}, published on Kaggle by S. Vidros et al. It contains 17,880 real-world job postings collected globally between 2012 and 2014. The schema includes 18 columns: 5 free-text fields (\texttt{title}, \texttt{company\_profile}, \texttt{description}, \texttt{requirements}, \texttt{benefits}), categorical credentials (\texttt{employment\_type}, \texttt{required\_experience}, \texttt{required\_education}, \texttt{industry}, \texttt{function}), and binary indicators (\texttt{telecommuting}, \texttt{has\_company\_logo}, \texttt{has\_questions}). Text fields are concatenated and cleaned. Crucially, missing company profile, salary range, and benefits are explicitly modeled as informative binary missingness signals.

\section{Dataset Statistics \& EDA}
Table~\ref{tab:dataset_stats} summarizes the dataset partitioning and attributes. Of the 17,880 total advertisements, 17,014 (95.16\%) are legitimate and only 866 (4.84\%) are fraudulent.

\begin{table}[htbp]
\caption{Dataset Partitioning \& Structural Breakdown}
\label{tab:dataset_stats}
\centering
\begin{tabular}{ll}
\toprule
\textbf{Attribute} & \textbf{Specification / Value} \\
\midrule
Total Advertisements & 17,880 job postings \\
Legitimate Listings ($y=0$) & 17,014 (95.16\%) \\
Fraudulent Postings ($y=1$) & 866 (4.84\%) \\
Missing Values & Salary (84.0\%), Profile (18.5\%), Logo (23.4\%) \\
Train Split (70\%) & 12,516 samples (606 Fraud, 4.84\%) \\
Validation Split (15\%) & 2,682 samples (130 Fraud, 4.85\%) \\
Test Split (15\%) & 2,682 samples (130 Fraud, 4.85\%) \\
\bottomrule
\end{tabular}
\end{table}

Exploratory analysis reveals that legitimate jobs have substantially higher company logo presence: advertisements lacking a corporate logo exhibit an alarming 10.74\% fraud rate, compared to merely 1.48\% for listings with logos (Fig.~\ref{fig:eda_fraud_rates}). Furthermore, fraudulent ads are significantly shorter and heavily cluster around missing company profiles and unspecified employment types.

\begin{figure}[htbp]
\centering
\includegraphics[width=0.9\columnwidth]{figures/fraud_rates_eda.png}
\caption{Fraud prevalence conditioned on company logo presence and employment classification.}
\label{fig:eda_fraud_rates}
\end{figure}

\section{Methodology}
\subsection{Learning Setting \& Multimodal Architecture}
To prevent feature leakage across partitions, we construct a scikit-learn \texttt{ColumnTransformer} fitted exclusively on the 70\% training split:
\begin{enumerate}
    \item \textbf{Structured Features (36-D):} Binary flags, character/word length counts, missingness indicators (\texttt{missing\_profile}, \texttt{missing\_salary}), and one-hot encoded categorical variables.
    \item \textbf{Text Features (10,000-D):} TF-IDF vectorization on word unigrams and bigrams ($1 \le n \le 2$), with sublinear term-frequency scaling and minimum document frequency $\text{min\_df}=3$.
    \item \textbf{Combined Pipeline (10,036-D):} Direct horizontal concatenation of normalized structured and sparse textual matrices.
\end{enumerate}

\subsection{Data Split Strategy \& Leakage Prevention}
A stratified 70/15/15 train/validation/test split is applied (\texttt{random\_state=42}). Imputers, scalers, and TF-IDF vocabularies are fitted strictly on the training partition. The validation set is utilized solely for decision threshold tuning, leaving the test set completely pristine until final evaluation.

\subsection{Parameter Settings \& Imbalance Handling}
To combat the 19:1 class imbalance, models employ cost-sensitive class reweighting (\texttt{class\_weight='balanced'}). Classification thresholds ($T \in [0.10, 0.90]$) are optimized on the validation split to maximize the fraud F1-score. Table~\ref{tab:hyperparams} describes the configuration.

\begin{table}[htbp]
\caption{Model Hyperparameters \& Validation Calibrated Thresholds}
\label{tab:hyperparams}
\centering
\begin{tabular}{lll}
\toprule
\textbf{Model} & \textbf{Hyperparameters} & \textbf{Opt. Threshold} \\
\midrule
Logistic Reg. & $C=1.0$, L2 penalty, balanced weights & $T^* = 0.77$ \\
Linear SVM & SGD log-loss, $\alpha=10^{-4}$, balanced & $T^* = 0.82$ \\
Random Forest & $n=100$, depth=15, balanced & $T^* = 0.72$ \\
\bottomrule
\end{tabular}
\end{table}

\section{Results and Analysis}
Table~\ref{tab:test_results} and Fig.~\ref{fig:pr_curves} present test set results on the combined multimodal representation ($N=2,682$, 130 fraud cases).

\begin{table}[htbp]
\caption{Test Set Evaluation on Combined Modalities ($N=2,682$)}
\label{tab:test_results}
\centering
\begin{tabular}{lcccccc}
\toprule
\textbf{Model} & \textbf{Thresh.} & \textbf{Prec.} & \textbf{Recall} & \textbf{F1} & \textbf{PR-AUC} & \textbf{ROC-AUC} \\
\midrule
Logistic Reg. & 0.77 & 0.8400 & \textbf{0.8077} & \textbf{0.8235} & \textbf{0.9018} & \textbf{0.9910} \\
Linear SVM & 0.82 & 0.7967 & 0.7538 & 0.7747 & 0.8676 & 0.9882 \\
Random Forest & 0.72 & \textbf{0.9394} & 0.4769 & 0.6327 & 0.7692 & 0.9727 \\
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[htbp]
\centering
\includegraphics[width=0.88\columnwidth]{figures/precision_recall_curves.png}
\caption{Precision-Recall curves comparing models against the 0.0484 random guess baseline.}
\label{fig:pr_curves}
\end{figure}

\subsection{Mandatory 3-Way Ablation Study}
To rigorously quantify the contribution of each data modality, the top-performing model (Logistic Regression) was trained on: (i) structured metadata only, (ii) text features only, and (iii) combined multimodal features. Results on the exact same test set are detailed in Table~\ref{tab:ablation} and Fig.~\ref{fig:ablation_chart}.

\begin{table}[htbp]
\caption{Mandatory Modality Ablation Study on Test Set}
\label{tab:ablation}
\centering
\begin{tabular}{lccccc}
\toprule
\textbf{Modality Setting} & \textbf{Dim.} & \textbf{Prec.} & \textbf{Recall} & \textbf{F1} & \textbf{PR-AUC} \\
\midrule
Structured Only & 36 & 0.2234 & 0.4692 & 0.3027 & 0.2118 \\
Text Only (TF-IDF) & 10,000 & 0.8145 & 0.7769 & 0.7953 & 0.8895 \\
\textbf{Combined (Both)} & \textbf{10,036} & \textbf{0.8400} & \textbf{0.8077} & \textbf{0.8235} & \textbf{0.9018} \\
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[htbp]
\centering
\includegraphics[width=0.88\columnwidth]{figures/ablation_comparison.png}
\caption{Modality ablation showing clear performance gains when fusing structured metadata with text.}
\label{fig:ablation_chart}
\end{figure}

\subsection{Analytical Discussion \& Error Analysis}
\textbf{1. Accuracy Fallacy:} A trivial baseline predicting all postings as real achieves 95.16\% accuracy, yet detects 0\% of fraudulent scams. Evaluating solely on accuracy permits rampant scam dissemination. Conversely, PR-AUC (0.9018) and Fraud F1 (0.8235) accurately measure true diagnostic utility under severe class skew.

\textbf{2. Multimodal Fusion Synergy:} Structured features alone attain only 0.3027 F1 due to low precision (many legitimate ads also lack logos). Text alone achieves 0.7953 F1. Fusing both yields an F1 increase of \textbf{+2.82 percentage points} and raises PR-AUC to 0.9018. Tabular missingness indicators provide grounding priors that resolve linguistic ambiguities in terse advertisements.

\textbf{3. Indicative Features \& False Positives:} Top positive coefficients (fraud indicators) include phrases such as \texttt{data entry}, \texttt{earn}, \texttt{link}, \texttt{000}, \texttt{administrative assistant}, and \texttt{staffing solutions}. Top negative coefficients (genuine indicators) include established corporate terms such as \texttt{full time}, \texttt{experience}, \texttt{team}, and \texttt{bachelor}.
Analysis of false positive cases reveals that legitimate commission-only clerical roles (e.g. Job \#6249, Sales Representative, and Job \#8194, Accounting Clerk) were misclassified because their postings lacked logos and utilized generic phrasing typical of phishing listings.

\section{Conclusion}
Fusing structured missingness indicators with unconstrained TF-IDF $n$-grams provides superior detection of fraudulent job postings (F1 = 0.8235, PR-AUC = 0.9018). Our ablation study verifies that multimodal fusion decisively outperforms text-only and metadata-only models. Validation threshold calibration effectively curbed false alarms while catching $>80\%$ of scams. Future work will investigate transformer-based contextual embeddings and URL destination auditing.

\section*{AI Use Disclosure}
I used Google DeepMind Antigravity / Gemini for assistance in drafting ColumnTransformer preprocessing code, refining visualization scripts, and formatting LaTeX tables. All model training pipelines, threshold calibrations, ablation experiments, and error analyses were independently executed, validated, and reviewed by me.

\begin{thebibliography}{00}
\bibitem{b1} S. Vidros, C. Kolias, G. Kambourakis, and L. Kayambaki, ``Automatic Detection of Online Recruitment Fraud: Characteristics, Methods, and a Public Dataset,'' \textit{Future Internet}, vol. 9, no. 1, p. 6, 2017.
\bibitem{b2} Kaggle, ``Real or Fake Job Postings Prediction (EMSCAD),'' \url{https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction}.
\bibitem{b3} F. Pedregosa \textit{et al.}, ``Scikit-learn: Machine Learning in Python,'' \textit{J. Mach. Learn. Res.}, vol. 12, pp. 2825--2830, 2011.
\end{thebibliography}

\end{document}
"""

with open(os.path.join(SOURCE_DIR, "70177814_B1_Report.tex"), "w", encoding="utf-8") as f:
    f.write(latex_content)
print(f"Generated LaTeX source at {os.path.join(SOURCE_DIR, '70177814_B1_Report.tex')}")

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
        
        # Header
        self.drawString(36, 810, "Introduction to Artificial Intelligence (AI-101) | Fall 2026")
        self.drawRightString(559, 810, "Task B1: Fraudulent Job Postings Detection (Mixed Modality)")
        self.line(36, 804, 559, 804)
        
        # Footer
        self.line(36, 38, 559, 38)
        self.drawString(36, 28, "The University of Lahore | Department of Intelligent Systems")
        self.drawRightString(559, 28, f"Page {self._pageNumber} of {page_count}")
        self.restoreState()


pdf_path = os.path.join(REPORT_DIR, "70177814_B1_Report.pdf")

doc = BaseDocTemplate(
    pdf_path,
    pagesize=A4,
    leftMargin=36,
    rightMargin=36,
    topMargin=42,
    bottomMargin=45
)

col_width = (595.27 - 72 - 14) / 2  # 254.6 pt
col_height = 841.89 - 42 - 45         # 754.8 pt

frame1 = Frame(36, 45, col_width, col_height, id='col1', leftPadding=0, rightPadding=4, topPadding=0, bottomPadding=0)
frame2 = Frame(36 + col_width + 14, 45, col_width, col_height, id='col2', leftPadding=4, rightPadding=0, topPadding=0, bottomPadding=0)

doc.addPageTemplates([PageTemplate(id='two_col', frames=[frame1, frame2])])

styles = getSampleStyleSheet()

title_style = ParagraphStyle(
    'DocTitle',
    parent=styles['Heading1'],
    fontName='Helvetica-Bold',
    fontSize=11.5,
    leading=13.5,
    alignment=1,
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
    alignment=4,
    spaceAfter=3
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
story.append(Paragraph("Task B1: Fraudulent Job Posting Detection with Mixed Modalities", title_style))
story.append(Paragraph("Pool B: Mixed (Numerical + Text) Modality | Supervised Imbalanced Classification", subtitle_style))
story.append(Paragraph("<b>Aima Imran</b> (Roll No: 70177814) &bull; Department of Intelligent Systems, The University of Lahore<br/>Repo: <font color='#004080'>https://github.com/Aima2-source/ai101-ml-assignment-70177814</font>", author_style))

# Abstract
story.append(Paragraph("<b><i>Abstract</i>—Online recruitment scams present grave threats to jobseekers. Detecting fraudulent postings necessitates uniting mixed modalities: free text alongside tabular metadata. We analyze the 17,880-record EMSCAD benchmark characterized by acute class imbalance (4.84% fraud). We construct a leak-free multimodal pipeline combining TF-IDF word n-grams (1 &le; n &le; 2) with missingness indicator features via ColumnTransformer. Evaluating across a stratified 70/15/15 split, cost-sensitive Logistic Regression with validation-tuned threshold (T=0.77) achieved a fraud F1 of 0.8235 and PR-AUC of 0.9018. A mandatory 3-way ablation study proves that combining structured and text features beats either modality alone (+2.82 points in F1 over text, +52.08 over structured).</b>", body_style))
story.append(Spacer(1, 2))

# 1. Introduction
story.append(Paragraph("1. INTRODUCTION", h1_style))
story.append(Paragraph("Digital recruitment platforms face mounting exploitation by fraudulent syndicates who publish deceptively authentic job advertisements to harvest credentials or advance fees. Analyzing such advertisements requires processing mixed modalities: unstructured textual descriptions and structured metadata (company logos, telecommuting options, credentials). Because scam listings comprise only 4.84% of ads, traditional classification accuracy is misleading. In this work, we engineer a leak-free multimodal ColumnTransformer pipeline, optimize decision thresholds on a validation split, and perform a mandatory 3-way modality ablation. Our key finding confirms that multimodal fusion significantly outperforms single-modality baselines, attaining a test PR-AUC of 0.9018 and fraud F1-score of 0.8235.", body_style))

# 2. Problem Statement
story.append(Paragraph("2. PROBLEM STATEMENT", h1_style))
story.append(Paragraph("Each job posting record is defined as a multimodal pair (<b>x</b><sub>struct</sub>, <b>x</b><sub>text</sub>). The ground truth target is binary: <i>y</i> &isin; {0, 1}, where <i>y=1</i> indicates a <b>Fraudulent</b> posting and <i>y=0</i> denotes a <b>Legitimate</b> ad. The primary metrics are minority-class F1-score and Precision-Recall AUC (PR-AUC). Due to severe class imbalance (19:1 ratio), an 'always-real' naive baseline achieves 95.16% accuracy while achieving zero recall on scams.", body_style))

# 3. Dataset Used
story.append(Paragraph("3. DATASET USED", h1_style))
story.append(Paragraph("We investigate the <i>Employment Scam Aegean Dataset (EMSCAD)</i> (Kaggle: shivamb/real-or-fake-fake-jobposting-prediction), containing 17,880 job postings collected by the University of the Aegean. It encompasses 18 attributes: 5 free-text fields (title, company profile, description, requirements, benefits), categorical credentials, and binary indicator flags. Text fields are concatenated, while missing company profiles, salary ranges, and benefits are explicitly modeled as predictive missingness signals.", body_style))

# 4. Dataset Statistics & EDA
story.append(Paragraph("4. DATASET STATISTICS & EDA", h1_style))
story.append(Paragraph("The dataset comprises 17,014 legitimate ads (95.16%) and 866 scams (4.84%). Missing value rates are severe: salary range (84.0%), department (64.6%), and company profile (18.5%). Job ads lacking a company logo show a 10.74% fraud rate, compared to merely 1.48% for ads with logos (Fig. 1).", body_style))

# Table 1: Dataset Stats
t1_data = [
    [Paragraph("<b>Attribute</b>", table_header), Paragraph("<b>Specification / Value</b>", table_header)],
    [Paragraph("Total Postings (N)", table_text), Paragraph("17,880 real-world job advertisements", table_text)],
    [Paragraph("Legitimate Listings (0)", table_text), Paragraph("17,014 samples (95.16%)", table_text)],
    [Paragraph("Fraudulent Postings (1)", table_text), Paragraph("866 samples (4.84%) — severe imbalance", table_text)],
    [Paragraph("Train / Val / Test Split", table_text), Paragraph("70% (12,516) / 15% (2,682) / 15% (2,682)", table_text)],
    [Paragraph("Key Missing Attributes", table_text), Paragraph("Salary: 84.0%, Education: 45.3%, Profile: 18.5%", table_text)]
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
story.append(Paragraph("<b>Table I:</b> EMSCAD dataset overview and partition sizes.", caption_style))
story.append(Spacer(1, 2))

# Figure 1: EDA
img_eda = os.path.join(FIG_DIR, "fraud_rates_eda.png")
if os.path.exists(img_eda):
    story.append(Image(img_eda, width=245, height=125))
    story.append(Paragraph("<b>Fig. 1:</b> Fraud prevalence by company logo and employment type.", caption_style))

# 5. Methodology
story.append(Paragraph("5. METHODOLOGY", h1_style))
story.append(Paragraph("<b>5.1 Feature Engineering & Multimodal Pipeline:</b> We build a ColumnTransformer incorporating: (1) Structured features (36-D): binary flags, word/char counts, missingness indicators, and one-hot categorical features; (2) Text features (10,000-D): TF-IDF word unigrams and bigrams (min_df=3, sublinear_tf=True); (3) Combined (10,036-D).", body_style))
story.append(Paragraph("<b>5.2 Data Split & Leakage Safeguards:</b> Stratified 70/15/15 train/val/test split. Preprocessors are strictly fitted on the 70% train split. The validation set is reserved for threshold tuning, preventing test contamination.", body_style))
story.append(Paragraph("<b>5.3 Models & Threshold Calibration:</b> We benchmark cost-sensitive Logistic Regression, Linear SVM (SGD log-loss), and Random Forest. Optimal classification thresholds were selected on the validation split maximizing Fraud F1.", body_style))

# Table 2: Hyperparameters
t2_data = [
    [Paragraph("<b>Model</b>", table_header), Paragraph("<b>Key Parameters</b>", table_header), Paragraph("<b>Opt. Thresh.</b>", table_header)],
    [Paragraph("Logistic Reg.", table_text), Paragraph("C=1.0, L2, balanced weights", table_text), Paragraph("T = 0.77", table_text)],
    [Paragraph("Linear SVM", table_text), Paragraph("SGD log-loss, &alpha;=1e-4, balanced", table_text), Paragraph("T = 0.82", table_text)],
    [Paragraph("Random Forest", table_text), Paragraph("n=100, depth=15, balanced", table_text), Paragraph("T = 0.72", table_text)]
]
t2 = Table(t2_data, colWidths=[65, 125, 55])
t2.setStyle(TableStyle([
    ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#0f2537')),
    ('GRID', (0,0), (-1,-1), 0.4, colors.HexColor('#cccccc')),
    ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ('TOPPADDING', (0,0), (-1,-1), 1.5),
    ('BOTTOMPADDING', (0,0), (-1,-1), 1.5),
]))
story.append(t2)
story.append(Paragraph("<b>Table II:</b> Model hyperparameter settings and tuned thresholds.", caption_style))
story.append(Spacer(1, 2))

# 6. Results and Analysis
story.append(Paragraph("6. RESULTS AND ANALYSIS", h1_style))
story.append(Paragraph("Table III details test set metrics on combined features (N=2,682, 130 fraud). Logistic Regression achieved the highest F1 (0.8235) and PR-AUC (0.9018).", body_style))

# Table 3: Combined Test Results
t3_data = [
    [Paragraph("<b>Model</b>", table_header), Paragraph("<b>T</b>", table_header), Paragraph("<b>Prec.</b>", table_header), Paragraph("<b>Recall</b>", table_header), Paragraph("<b>F1</b>", table_header), Paragraph("<b>PR-AUC</b>", table_header)],
    [Paragraph("Logistic Reg.", table_text), Paragraph("0.77", table_text), Paragraph("0.8400", table_text), Paragraph("<b>0.8077</b>", table_text), Paragraph("<b>0.8235</b>", table_text), Paragraph("<b>0.9018</b>", table_text)],
    [Paragraph("Linear SVM", table_text), Paragraph("0.82", table_text), Paragraph("0.7967", table_text), Paragraph("0.7538", table_text), Paragraph("0.7747", table_text), Paragraph("0.8676", table_text)],
    [Paragraph("Random Forest", table_text), Paragraph("0.72", table_text), Paragraph("<b>0.9394</b>", table_text), Paragraph("0.4769", table_text), Paragraph("0.6327", table_text), Paragraph("0.7692", table_text)]
]
t3 = Table(t3_data, colWidths=[65, 26, 40, 40, 39, 44])
t3.setStyle(TableStyle([
    ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#0f2537')),
    ('GRID', (0,0), (-1,-1), 0.4, colors.HexColor('#cccccc')),
    ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ('TOPPADDING', (0,0), (-1,-1), 1.5),
    ('BOTTOMPADDING', (0,0), (-1,-1), 1.5),
]))
story.append(t3)
story.append(Paragraph("<b>Table III:</b> Test set evaluation for combined modalities (Fraud=Positive).", caption_style))
story.append(Spacer(1, 2))

# Figure 2: PR Curves
img_pr = os.path.join(FIG_DIR, "precision_recall_curves.png")
if os.path.exists(img_pr):
    story.append(Image(img_pr, width=245, height=135))
    story.append(Paragraph("<b>Fig. 2:</b> Test set Precision-Recall curves for combined models.", caption_style))

# Mandatory Ablation Study
story.append(Paragraph("<b>Mandatory 3-Way Ablation Study:</b>", h2_style))
story.append(Paragraph("We systematically compare Logistic Regression on: (i) Structured features only, (ii) Text features only, and (iii) Combined modalities (Table IV, Fig. 3).", body_style))

# Table 4: Ablation Table
t4_data = [
    [Paragraph("<b>Modality Setting</b>", table_header), Paragraph("<b>Dim.</b>", table_header), Paragraph("<b>Prec.</b>", table_header), Paragraph("<b>Recall</b>", table_header), Paragraph("<b>F1</b>", table_header), Paragraph("<b>PR-AUC</b>", table_header)],
    [Paragraph("Structured Only", table_text), Paragraph("36", table_text), Paragraph("0.2234", table_text), Paragraph("0.4692", table_text), Paragraph("0.3027", table_text), Paragraph("0.2118", table_text)],
    [Paragraph("Text Only (TF-IDF)", table_text), Paragraph("10k", table_text), Paragraph("0.8145", table_text), Paragraph("0.7769", table_text), Paragraph("0.7953", table_text), Paragraph("0.8895", table_text)],
    [Paragraph("<b>Combined (Both)</b>", table_text), Paragraph("10k+", table_text), Paragraph("<b>0.8400</b>", table_text), Paragraph("<b>0.8077</b>", table_text), Paragraph("<b>0.8235</b>", table_text), Paragraph("<b>0.9018</b>", table_text)]
]
t4 = Table(t4_data, colWidths=[80, 26, 36, 36, 36, 40])
t4.setStyle(TableStyle([
    ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#0f2537')),
    ('GRID', (0,0), (-1,-1), 0.4, colors.HexColor('#cccccc')),
    ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ('TOPPADDING', (0,0), (-1,-1), 1.5),
    ('BOTTOMPADDING', (0,0), (-1,-1), 1.5),
]))
story.append(t4)
story.append(Paragraph("<b>Table IV:</b> Mandatory modality ablation study on test set.", caption_style))
story.append(Spacer(1, 2))

# Figure 3: Ablation chart
img_ab = os.path.join(FIG_DIR, "ablation_comparison.png")
if os.path.exists(img_ab):
    story.append(Image(img_ab, width=245, height=130))
    story.append(Paragraph("<b>Fig. 3:</b> Ablation metrics demonstrating superiority of multimodal fusion.", caption_style))

story.append(Paragraph("<b>Analytical Questions Answered:</b>", h2_style))
story.append(Paragraph("<b>1. Accuracy Fallacy:</b> An 'always real' dummy model attains 95.16% accuracy while achieving 0% fraud recall, letting 100% of scammers operate undetected. PR-AUC and minority F1 are the required metrics.", body_style))

story.append(Paragraph("<b>2. Fusion Synergy:</b> Combining structured metadata and text features yields an F1 gain of +2.82 points (0.7953 &rarr; 0.8235) and +1.23 points in PR-AUC (0.8895 &rarr; 0.9018) over text alone, and +52.08 points over structured features alone. Metadata indicators (missing profile, logo absence) anchor decisions when text is ambiguous.", body_style))

story.append(Paragraph("<b>3. Predictive Features & False Positives:</b> Dominant fraud indicators include phrases like 'link', 'data entry', 'earn', '000', 'administrative assistant', and 'staffing solutions'. Top genuine indicators include 'full time', 'team', and 'bachelor'. False positives occur on legitimate commission-only roles (e.g. Job #6249, #8194) that lacked logos and used generic clerical terms.", body_style))

# 7. Conclusion
story.append(Paragraph("7. CONCLUSION", h1_style))
story.append(Paragraph("Multimodal fusion uniting structured missingness indicators with TF-IDF n-grams establishes highly reliable fraud detection (F1=0.8235, PR-AUC=0.9018). Our ablation confirms multimodal features decisively surpass single-modality models. Future work will investigate dense transformer embeddings (MiniLM) and URL verification.", body_style))

# AI Use Disclosure & References
story.append(Paragraph("AI USE DISCLOSURE", h1_style))
story.append(Paragraph("I used Google DeepMind Antigravity / Gemini for debugging the ColumnTransformer pipeline, generating plotting scripts, and formatting LaTeX tables. All model training pipelines, threshold calibrations, ablation experiments, and error analyses were independently executed, validated, and reviewed by me.", body_style))

story.append(Paragraph("REFERENCES", h1_style))
story.append(Paragraph("[1] S. Vidros et al., 'Automatic Detection of Online Recruitment Fraud,' <i>Future Internet</i>, vol. 9, no. 1, p. 6, 2017.<br/>[2] EMSCAD: Kaggle shivamb/real-or-fake-fake-jobposting-prediction.<br/>[3] F. Pedregosa et al., 'Scikit-learn: Machine Learning in Python,' <i>JMLR</i>, vol. 12, pp. 2825-2830, 2011.", body_style))

doc.build(story, canvasmaker=NumberedCanvas)
print(f"Successfully generated 2-page double-column PDF at {pdf_path}")
