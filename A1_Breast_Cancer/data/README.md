# Task A1: Breast Cancer Wisconsin (Diagnostic) Dataset

## Dataset Overview
- **Name:** Breast Cancer Wisconsin (Diagnostic)
- **Source:** UCI Machine Learning Repository (Dataset ID: 17) / Scikit-learn
- **URL:** https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic
- **Size:** 569 instances, 30 continuous real-valued features computed from digitized fine needle aspirate (FNA) images of breast masses.
- **Target:** Diagnosis — Malignant (`1`, 212 samples) or Benign (`0`, 357 samples).

## How to Access
This dataset is bundled directly in scikit-learn and can be loaded in Python without any external file download:

```python
from sklearn.datasets import load_breast_cancer

# Load dataset
data = load_breast_cancer()
X = data.data
# Note: In sklearn, 0=malignant and 1=benign.
# We map malignant=1 (positive class) and benign=0 for standard clinical screening:
y = (data.target == 0).astype(int)
feature_names = data.feature_names
```

Alternatively, it can be fetched via `ucimlrepo`:
```bash
pip install ucimlrepo
```
```python
from ucimlrepo import fetch_ucirepo
breast_cancer = fetch_ucirepo(id=17)
X = breast_cancer.data.features
y = breast_cancer.data.targets
```
