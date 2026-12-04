# Early-Warning Prediction of Student Dropout
**CMP6202 Artificial Intelligence and Machine Learning, Individual Coursework (Student ID 24189540)**

This project builds and evaluates supervised machine-learning models that predict whether a university student will **drop out**, still be **enrolled**, or **graduate** at the end of the normal course duration. The aim is to support an early-warning service that lets a Student Success team offer help before students leave.

## Dataset
| | |
|---|---|
| **Name** | Predict Students' Dropout and Academic Success |
| **Source** | UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/697 |
| **Original creators** | Realinho, V., Vieira Martins, M., Machado, J. and Baptista, L. (Polytechnic Institute of Portalegre, Portugal) |
| **Size** | 4,424 students × 36 features + 1 target (`Target`: Dropout / Enrolled / Graduate) |
| **Licence** | Creative Commons Attribution 4.0 International (CC BY 4.0), which permits academic use with attribution |
| **File** | `data/raw/data.csv` (unmodified original; semicolon-separated) |

Citation: Realinho, V., Machado, J., Baptista, L. and Martins, M.V. (2022) 'Predicting Student Dropout and Academic Success', *Data*, 7(11), 146. https://doi.org/10.3390/data7110146

## Repository structure
```
├── README.md                     ← this file
├── requirements.txt              ← Python packages
├── data/raw/data.csv             ← original dataset (unchanged)
├── notebooks/
│   └── student_dropout_analysis.ipynb   ← full, commented analysis (already executed)
├── figures/                      ← every figure used in the report (300 dpi PNG)
├── results/                      ← CSV tables of all experiment results
└── models/                       ← final fitted pipeline (joblib)
```

## How to run
### Option 1: Google Colab (no installation)
1. Go to https://colab.research.google.com, then **File → Open notebook → GitHub**.
2. Paste `https://github.com/Abubakarbindo/CMP6202-student-dropout-24189540` and open `notebooks/student_dropout_analysis.ipynb`.
3. **Runtime → Run all.** The first cell detects Colab and clones this repository automatically, so the data and output folders are found.

### Option 2: Local machine
```bash
git clone https://github.com/Abubakarbindo/CMP6202-student-dropout-24189540.git
cd CMP6202-student-dropout-24189540
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/student_dropout_analysis.ipynb
```
Then run all cells. A full run takes roughly 10–25 minutes, depending on CPU cores; most of the time is hyperparameter tuning.

## Reproducibility
* A single random seed (`SEED = 42`) controls the train/test split, cross-validation folds, model training and hyperparameter search.
* The data is split **80/20, stratified by outcome**, *before* any exploration; EDA uses the training set only.
* All pre-processing (imputation, scaling, one-hot encoding with rare-category grouping) is inside scikit-learn `Pipeline`s, so it is fitted on training folds only. This prevents data leakage.
* Re-running the notebook regenerates every figure in `figures/` and every table in `results/`.
* The saved model in `models/` was created using scikit-learn 1.9.1. To load it, use the compatible environment specified in `requirements-exact.txt`. Alternatively, rerun the notebook, which retrains and saves the model using the installed package versions.

## Method summary
1. **Data audit and cleaning:** fixed a hidden tab/BOM in the headers and a misspelt column. Treated structurally-missing zero grades (students enrolled in no units) as missing, with an indicator flag. Grouped rare levels of high-cardinality coded categories.
2. **Feature sets by time of availability:** **A** = enrolment only (day one). **B** = A + first-semester results (main early-warning model). **C** = B + second-semester results (reference only, because that data arrives too late for early intervention).
3. **Models:** majority-class dummy baseline, Logistic Regression, Random Forest, Histogram Gradient Boosting, all with balanced class weights.
4. **Validation:** stratified 5-fold cross-validation and `RandomizedSearchCV` (160 settings in total), optimising macro-F1.
5. **Evaluation:** macro-F1, balanced accuracy, per-class recall, ROC-AUC and confusion matrices on the held-out test set. Also a corrected resampled t-test (Nadeau and Bengio, 2003), permutation importance, decision-threshold tuning for dropout screening, and learning/validation curves.

## Key results
Held-out test set (885 students):

| Model (tuned) | Feature set | Macro-F1 | Balanced acc. | Dropout recall | ROC-AUC |
|---|---|---|---|---|---|
| Dummy (majority class) | – | 0.22 | 0.33 | 0.00 | 0.50 |
| Logistic Regression | A: enrolment | 0.56 | 0.58 | 0.58 | 0.76 |
| Gradient Boosting | A: enrolment | 0.57 | 0.58 | 0.59 | 0.77 |
| Logistic Regression | B: + semester 1 | 0.67 | 0.68 | 0.67 | 0.87 |
| Random Forest | B: + semester 1 | 0.68 | 0.69 | 0.69 | 0.87 |
| Gradient Boosting (selected by CV) | B: + semester 1 | 0.67 | 0.67 | 0.67 | 0.87 |

* First-semester results are the most valuable information. The engineered *approval rate* is the most important feature, followed by tuition-fee status.
* The three tuned algorithms are **not significantly different** (corrected resampled t-test, p > 0.2).
* Tuning the dropout decision threshold raises dropout recall on the test set from **0.67 to 0.82**, at the cost of more false alarms (precision 0.80 → 0.65).
* Full tables are in `results/`, and figures in `figures/`.

## References for code
* Pedregosa, F. *et al.* (2011) 'Scikit-learn: Machine Learning in Python', *Journal of Machine Learning Research*, 12, pp. 2825–2830.
* scikit-learn developers (n.d.) *scikit-learn User Guide*. Available at: https://scikit-learn.org/stable/user_guide.html
* Nadeau, C. and Bengio, Y. (2003) 'Inference for the Generalization Error', *Machine Learning*, 52(3), pp. 239–281.
