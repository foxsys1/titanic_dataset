# Titanic Survival Prediction (Ablation-Driven)

Kaggle Titanic, but built as an honest engineering exercise rather than a leaderboard sprint. The focus was never "throw 40 features at a gradient booster," but to **measure each feature's marginal contribution on identical folds**, and to hunt for the one non-obvious signal that actually moves the needle.

**Best 5-Fold CV Accuracy: 0.841** (CatBoost, full feature set).

---

## 1. The Ablation Table (CV Accuracy Per Step, Per Model)

Instead of adding features and hoping, the notebook reports CV accuracy after each cumulative step, for every model family, on the same folds:

| Step | Feature Added | XGBoost | CatBoost | RandomForest | Logistic |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 0 | Sex + Pclass | 0.773 | 0.773 | 0.773 | 0.787 |
| 1 | + Age, Fare | 0.823 | 0.833 | 0.826 | 0.786 |
| 2 | + FamilySize | 0.820 | 0.834 | 0.819 | 0.793 |
| 3 | + Title | 0.822 | 0.836 | 0.818 | 0.826 |
| 4 | + Group (ticket size) | 0.824 | 0.839 | 0.823 | 0.825 |
| 5 | + Deck | 0.820 | 0.835 | 0.821 | 0.828 |
| 6 | + Embarked | 0.812 | 0.835 | 0.812 | 0.829 |
| 7 | **+ Ticket Survival Rate** | 0.825 | **0.841** | 0.822 | 0.835 |

**Two honest observations:**
1. **Almost all of the gain arrives at Step 1 (Age + Fare).** Everything after that is single-digit decimals within noise on 891 rows.
2. **Deck does *not* pay for itself here.** The typical "Kaggle flex" of extracting deck letters from `Cabin` actually *reduced* scores slightly for tree models (0.836 → 0.835 CatBoost). Too sparse, too many missing values.

---

## 2. The One Non-Obvious Feature: `TicketSurvival`

Step 7 is the interesting one. Titanic tickets were often shared by families and groups, and **groups tended to live or die together**. So the ticket itself carries survival information that no single passenger row contains.

Implemented as a proper scikit-learn transformer (`BaseEstimator` / `TransformerMixin`) with smoothing:

```python
rate = np.where(counts > 0, survived / counts, self.prior_)
```

**The leakage trap:** I originally computed the group survival rate directly on the whole dataset with `groupby.transform`, which inflated CV accuracy dramatically. The fix was to split `fit` (learns rates on Train only) from `transform` (applies to Test). Fitting on train means the validation fold never sees its own target — CV drops by ~0.5% but is now honest.

---

## 3. Validation Strategy — a Real Iteration

| Date | Change | What Happened |
| :--- | :--- | :--- |
| **Nov 17** | Initial: XGBoost + CatBoost + Logistic, simple `KFold`, features: FamilySize, GroupSize, ISAlone, Title, Deck | Non-satisfactory (~0.78–0.80). Model was too complex and overfit. |
| **Nov 18** | Added modular ablation logic; refactored pipeline; bug fix | Clean map of what actually helps — stabilized base at 0.833 (CatBoost). |
| **Nov 18** | Age imputation based on **Title median** (Mr/Mrs/Miss/Master/Rare) rather than global median | Slightly *worse* (0.833 → 0.832). Interesting: `Master` median matters most, global was fine. |
| **Nov 19** | Switched `RepeatedStratifiedKFold` → **`StratifiedGroupKFold`** grouped by ticket | Result *unchanged*. Confirmed leakage was already handled by the transformer design, but group CV better reflects real train/test split. |
| **Nov 20** | Added `TicketSurvival` target encoder with `fit`/`transform` separation | **Huge improvement (0.833 → 0.841).** The single biggest non-noisy gain after Age+Fare. |

---

## 4. Pipeline & Method

1. **Column type map** (`num`, `cat`, `ord`, `ticket`) → `ColumnTransformer` with median/most-frequent imputers per type, one-hot for nominal, explicit category order for ordinal (`Pclass`, `Deck`).
2. **`add_features`:** FamilySize, Title extracted from `Name` and collapsed to `Mr / Miss / Mrs / Master / Rare`, ticket group size, deck letter from `Cabin`.
3. **Tune** XGBoost, CatBoost, RandomForest, and LogisticRegression with `RandomizedSearchCV` over 5 folds, scored on accuracy.
4. **Keep best per family**, fit on full training set, average predicted probabilities.
5. **Write blend** as `submission*.csv`.

*(Note: `submission2.csv` through `submission6.csv` are kept on purpose so the filenames trace the order of experiments).*

---

## 5. How to Run

```bash
pip install pandas numpy scikit-learn xgboost catboost
cd titanic_dataset
jupyter notebook notebooks/titanic_analysis.ipynb
```

*(Note: `data/train.csv` and `data/test.csv` are committed, so the notebook runs as-is).*

---

## 6. Caveats & Next Steps

- 5-fold CV on 891 rows means any step moving by **less than ~0.01** is inside the noise. Step 1 is real; Step 5 (Deck) probably isn't.
- **Next experiments:**
  - Repeated stratified folds to tighten the error bars on each ablation step.
  - Try dropping imputation in favor of a model that handles missing values natively (CatBoost handles NaN well, but our imputers may be losing structure).
  - Test whether `Cabin`'s "has cabin" binary is more useful than the raw deck letter.
