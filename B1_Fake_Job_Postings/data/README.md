# Task B1: Real or Fake Job Postings (EMSCAD) Dataset

## Dataset Overview
- **Name:** Real or Fake Job Postings (Employment Scam Aegean Dataset - EMSCAD)
- **Source:** Kaggle (`shivamb/real-or-fake-fake-jobposting-prediction`) / University of the Aegean
- **URL:** https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction
- **Size:** 17,880 job postings × 18 columns (including `job_id` and target `fraudulent`).
- **Class Balance:** 17,014 Legitimate (`0`, ~95.16%) vs. 866 Fraudulent (`1`, ~4.84%) — severe class imbalance.

## Dataset Fields
- **Free Text:** `title`, `company_profile`, `description`, `requirements`, `benefits`
- **Categorical:** `employment_type`, `required_experience`, `required_education`, `industry`, `function`, `location`
- **Binary / Numerical Flags:** `telecommuting`, `has_company_logo`, `has_questions`, `salary_range`
- **Target:** `fraudulent` (`1` = fake/scam posting, `0` = genuine)

## How to Download
To obtain the dataset from Kaggle via the Kaggle CLI:

```bash
kaggle datasets download -d shivamb/real-or-fake-fake-jobposting-prediction --unzip -p B1_Fake_Job_Postings/data/
```

Or download manually from [Kaggle](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction) and place `fake_job_postings.csv` inside this `B1_Fake_Job_Postings/data/` directory.
