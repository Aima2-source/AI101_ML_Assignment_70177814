# AI Use Disclosure

**Course:** Introduction to Artificial Intelligence (AI-101) | Fall 2026  
**Instructor:** Dr. Muhammad Awais  
**Student Name:** Aima Imran  
**Roll Number:** 70177814  
**Section:** Fall 2026 AI-101  
**Repository:** [https://github.com/Aima2-source/ai101-ml-assignment-70177814](https://github.com/Aima2-source/ai101-ml-assignment-70177814)

---

## Disclosure Statement

I used **Google DeepMind Antigravity / Gemini 3.8 Flash** for:
- Writing boilerplate Python code for data pipelines, cross-validation grids, and exploratory data analysis plotting routines.
- Structuring the IEEE double-column LaTeX and ReportLab PDF document generation.
- Drafting initial templates for markdown documentation and metric comparison summaries.

### Generated or Substantially Assisted Components
The following parts were generated or substantially assisted by AI:
1. **Task A1 (Breast Cancer Diagnosis):**
   - Boilerplate cross-validation grid setup and ROC/PR plotting routines.
   - Initial code structure for decision threshold search and feature importance horizontal bar plots.
2. **Task B1 (Fraudulent Job Postings Detection):**
   - Scikit-learn `ColumnTransformer` boilerplate uniting `TfidfVectorizer` for unconstrained text fields and `OneHotEncoder` / `StandardScaler` for structured metadata.
   - Validation split threshold optimization search loop for maximizing the minority fraud class F1-score.
3. **Task C3 (Image Captioning with CNN Encoder and LSTM Decoder):**
   - Autoregressive beam search decoding loops with hypothesis tracking and length normalization.
   - Corpus BLEU score computation using NLTK `corpus_bleu` with smoothing functions.
4. **Report Authoring:**
   - IEEE 2-column LaTeX document formatting and ReportLab PDF layout generation.

### Verification and Academic Integrity
I verified this content by:
- Executing every notebook cell from start to finish within the course Python 3.11 environment.
- Re-running end-to-end Python test scripts, inspecting stdout outputs, and validating that all numbers and tables in the reports match the notebook cell outputs exactly.
- Checking data transformations against course slides and scikit-learn library documentation to guarantee zero data leakage (all scalers, imputers, encoders, and TF-IDF vectorizers are fitted strictly on training partitions).
- Reviewing model behavior, error analyses, and domain interpretations across all three modalities.

All experiments, results, figures, and analytical discussions in this repository were produced, executed, and verified by me, and I take full responsibility for this work.
