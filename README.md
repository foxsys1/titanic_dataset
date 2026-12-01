# titanic_dataset

Kaggle Titanic, worked one feature at a time. The repo is less a leaderboard attempt
and more a record of measuring each addition instead of guessing at it.

**Best 5 fold CV accuracy: 0.841** (CatBoost, with the full feature set).

## The measurement that organises everything

Instead of adding features and hoping, the notebook reports CV accuracy after each
cumulative step, for every model family, on the same folds:

| Step | Feature | XGBoost | CatBoost | RandomForest | Logistic |
| --- | --- | --- | --- | --- | --- |
| 0 | Sex + Pclass | 0.773 | 0.773 | 0.773 | 0.787 |
| 1 | + Age, Fare | 0.823 | 0.833 | 0.826 | 0.786 |
| 2 | + FamilySize | 0.820 | 0.834 | 0.819 | 0.793 |
| 3 | + Title | 0.822 | 0.836 | 0.818 | 0.826 |
| 4 | + group | 0.824 | 0.839 | 0.823 | 0.825 |
| 5 | + Deck | 0.820 | 0.835 | 0.821 | 0.828 |
| 6 | + Embarked | 0.812 | 0.835 | 0.812 | 0.829 |
| 7 | + Ticket survival rate | 0.825 | **0.841** | 0.822 | 0.835 |

Two things worth noting. Almost all of the gain arrives at step 1, which is Age and
Fare. And Deck, the usual Kaggle flex, does not pay for itself here.

## The one non-obvious feature

The step 7 column is a custom scikit-learn transformer, `TicketSurvival`. Titanic
tickets were shared by groups, and groups tended to live or die together, so the ticket
itself carries survival information that no single passenger row does.

It is a smoothed target encoder written as a `BaseEstimator` / `TransformerMixin`:

```python
rate = np.where(counts > 0, survived / counts, self.prior_)
```

It learns only inside `fit`, so it sits in the pipeline and cannot see the validation
fold. Tuning it with raw means would have leaked the target and inflated CV.

## Method

1. Column type map (`num`, `cat`, `ord`, `ticket`), then a `ColumnTransformer` with
   median or most frequent imputers per type, one hot encoding for nominal columns, and
   explicit category order for ordinal ones (`Pclass`, `Deck`).
2. `add_features`: family size, title extracted from `Name` and collapsed to
   `Mr / Miss / Mrs / Master / Rare`, ticket group size, deck letter from `Cabin`.
3. Tune XGBoost, CatBoost, RandomForest and LogisticRegression with
   `RandomizedSearchCV` over 5 folds, scored on accuracy.
4. Keep the best configuration per family (`trees` versus `linear`), fit each on the
   full training set, then average the predicted probabilities.
5. Write the blend as `submission*.csv`.

`submission2.csv` through `submission6.csv` are the intermediate submissions kept on
purpose, so the file names trace the order of experiments.

## Run it

```bash
pip install pandas numpy scikit-learn xgboost catboost
cd titanic_dataset
jupyter notebook notebooks/titanic_analysis.ipynb
```

`data/train.csv` and `data/test.csv` are committed, so the notebook runs as is.

## Layout

```
data/                      Kaggle train and test splits
notebooks/titanic_analysis.ipynb
submission2..6.csv         one file per iteration
```

## Notes

- The CV numbers are 5 fold on 891 rows, so a step that moves by less than about 0.01 is
  inside the noise. The step 1 jump is real; step 5, deck, probably is not.
- Next things I want to try: cross validation with repeated folds to tighten the error
  bars, and dropping the imputation in favour of a model that handles missing values
  natively.


## Overview

Clean, structured implementation and documentation.
