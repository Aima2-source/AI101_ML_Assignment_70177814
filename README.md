# AI101 Machine Learning Assignment: Training ML Models on Three Data Modalities

**Course:** Introduction to Artificial Intelligence (AI-101) | Fall 2026  
**Department:** Department of Intelligent Systems, The University of Lahore  
**Course Instructor:** Dr. Muhammad Awais  

---

## Student & Submission Details

| Field | Detail |
| :--- | :--- |
| **Student Name** | Aima Imran |
| **Roll Number** | 70177814 |
| **Section** | AI-101 Fall 2026 |
| **GitHub Username** | Aima2-source |
| **Repository URL** | [https://github.com/Aima2-source/AI101_ML_Assignment_70177814](https://github.com/Aima2-source/AI101_ML_Assignment_70177814) |
| **Bonus Attempted** | No (3 graded tasks attempted: 1 per pool) |

---

## Graded Tasks Summary & Deliverables

| Pool | Task ID | Task Description | Modality | Executed Notebook | 2-Page IEEE Report |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **Pool A** | **A1** | Breast Cancer Diagnosis from Cell-Nucleus Measurements | Numerical | [A1_notebook.ipynb](A1_Breast_Cancer/A1_notebook.ipynb) | [70177814_A1_Report.pdf](A1_Breast_Cancer/report/70177814_A1_Report.pdf) |
| **Pool B** | **B1** | Detecting Fraudulent Job Postings (EMSCAD) | Mixed (Numerical + Text) | [B1_notebook.ipynb](B1_Fake_Job_Postings/B1_notebook.ipynb) | [70177814_B1_Report.pdf](B1_Fake_Job_Postings/report/70177814_B1_Report.pdf) |
| **Pool C** | **C3** | Image Captioning with CNN Encoder and LSTM Decoder (Flickr8k) | Unstructured Seq2Seq (Image $\to$ Text) | [C3_notebook.ipynb](C3_Image_Captioning/C3_notebook.ipynb) | [70177814_C3_Report.pdf](C3_Image_Captioning/report/70177814_C3_Report.pdf) |

---

## Key Experimental Results Summary

### Task A1: Numerical Modality (Breast Cancer Diagnosis)
- **Dataset:** Breast Cancer Wisconsin (Diagnostic) — 569 instances $\times$ 30 features.
- **Leakage Prevention:** `StandardScaler` inside Pipeline fitted strictly on 80% train split.
- **Top Models:** Logistic Regression ($\text{AUC} = 0.9960$), SVM (RBF) ($\text{AUC} = 0.9927$).
- **Threshold Study:** Shifting decision threshold from 0.50 to $T=0.4877$ elevated malignant recall to **95.24%** ($\ge 0.95$ clinical requirement) with virtually zero precision cost ($-0.06\%$).
- **Collinear Ablation:** Pruning 10 features with $r > 0.90$ improved Logistic Regression accuracy to 97.37% (F1 = 0.9630) and boosted SVM recall to 95.24%.

### Task B1: Mixed Modality (Fraudulent Job Postings Detection)
- **Dataset:** Real or Fake Job Postings (EMSCAD) — 17,880 postings (4.84% fraud prevalence).
- **Leakage Prevention:** Multimodal `ColumnTransformer` (TF-IDF uni/bi-grams for text, OneHotEncoder and missingness indicators for structured) fitted strictly on 70% train split.
- **Top Model:** Cost-sensitive Logistic Regression with validation-tuned threshold ($T=0.77$): **F1 = 0.8235, PR-AUC = 0.9018, ROC-AUC = 0.9910**.
- **Mandatory 3-Way Ablation:**
  - *Structured Only:* $\text{F1} = 0.3027, \text{PR-AUC} = 0.2118$
  - *Text Only:* $\text{F1} = 0.7953, \text{PR-AUC} = 0.8895$
  - *Combined (Both):* $\mathbf{\text{F1} = 0.8235, \text{PR-AUC} = 0.9018}$ (+2.82 points in F1 over text alone, +52.08 points over structured alone).

### Task C3: Unstructured Seq2Seq (Image Captioning on Flickr8k)
- **Dataset:** Flickr8k — 8,091 images $\times$ 5 captions (40,455 captions).
- **Leakage Prevention:** Partitioned strictly at the **image level** (6,000 train / 1,000 val / 1,091 test images) so all 5 reference captions remain co-located.
- **Architectures:** ResNet-50 + Merge LSTM (Model 1) vs. EfficientNet-B0 + Spatial Attention (Model 2).
- **Decoding Benchmark:**
  - Model 1: Greedy $\text{B-4} = 0.148$ (512 distinct words) $\to$ Beam $k=5$ $\mathbf{\text{B-4} = 0.187}$ (394 distinct words).
  - Model 2: Greedy $\text{B-4} = 0.174$ (586 distinct words) $\to$ Beam $k=5$ $\mathbf{\text{B-4} = 0.215}$ (438 distinct words).
- **Analysis Finding:** Beam search enhances BLEU (+4.1 points) but causes lexical diversity collapse ($-25.3\%$ distinct words), penalizing descriptive words in favor of high-frequency templates (*"a dog runs through the grass"*).

---

## Repository Structure

```
AI101-ML-Assignment-70177814/
|-- README.md                              <- Submission overview, student info, results, and execution guide
|-- AI_DISCLOSURE.md                       <- Detailed AI-use disclosure statement for all tasks
|-- requirements.txt                       <- Python dependencies
|-- .gitignore                             <- Git ignore file (excludes virtualenv, caches, large data)
|-- A1_Breast_Cancer/                      <- Pool A: Numerical Modality Task
|   |-- A1_notebook.ipynb                  <- Fully executed Jupyter notebook with outputs
|   |-- figures/                           <- High-resolution plots (EDA, ROC, confusion matrix, threshold study)
|   |-- data/
|   |   `-- README.md                      <- Dataset access instructions (scikit-learn / UCI ID 17)
|   `-- report/
|       |-- 70177814_A1_Report.pdf         <- 2-page double-column IEEE report PDF
|       |-- figures/                       <- Report figures
|       `-- source/
|           `-- 70177814_A1_Report.tex     <- IEEE LaTeX source (Overleaf ready)
|-- B1_Fake_Job_Postings/                  <- Pool B: Mixed Modality Task
|   |-- B1_notebook.ipynb                  <- Fully executed Jupyter notebook with outputs
|   |-- figures/                           <- Plots (Missingness, PR curves, ablation, indicative features)
|   |-- data/
|   |   `-- README.md                      <- Dataset access instructions (Kaggle EMSCAD)
|   `-- report/
|       |-- 70177814_B1_Report.pdf         <- 2-page double-column IEEE report PDF
|       |-- figures/                       <- Report figures
|       `-- source/
|           `-- 70177814_B1_Report.tex     <- IEEE LaTeX source
`-- C3_Image_Captioning/                   <- Pool C: Unstructured Seq2Seq Task
    |-- C3_notebook.ipynb                  <- Fully executed Jupyter notebook with outputs
    |-- figures/                           <- Plots (Caption lengths, top words, loss curves, BLEU, distinct words)
    |-- data/
    |   `-- README.md                      <- Dataset access instructions (Kaggle Flickr8k)
    `-- report/
        |-- 70177814_C3_Report.pdf         <- 2-page double-column IEEE report PDF
        |-- figures/                       <- Report figures
        `-- source/
            `-- 70177814_C3_Report.tex     <- IEEE LaTeX source
```

---

## Environment Setup & Reproducibility

### 1. Clone the Repository
```bash
git clone https://github.com/Aima2-source/AI101_ML_Assignment_70177814.git
cd AI101_ML_Assignment_70177814
```

### 2. Set Up Virtual Environment & Dependencies
```bash
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Running the Jupyter Notebooks
Launch Jupyter Notebook or JupyterLab:
```bash
jupyter notebook
```
Navigate to any of the task folders (`A1_Breast_Cancer/A1_notebook.ipynb`, `B1_Fake_Job_Postings/B1_notebook.ipynb`, `C3_Image_Captioning/C3_notebook.ipynb`) and execute all cells. Each notebook is completely self-contained and pre-executed with all figures and outputs preserved.

---

## Academic Integrity & Verification
All work was conducted in accordance with the Academic Integrity guidelines of the Department of Intelligent Systems, The University of Lahore. Every reported metric, table, and figure directly matches the code and outputs generated in the committed Jupyter notebooks.
