# Customer Churn Prediction

Can historical telecom account data help prioritize a retention review? This exploratory notebook compares three tree-based classifiers on a stratified holdout.

## What the notebook shows

| Model | Test accuracy | Churn precision | Churn recall | Churn F1 |
| --- | ---: | ---: | ---: | ---: |
| Random Forest | 96.0% | 0.88 | 0.87 | 0.87 |
| XGBoost | 95.3% | 0.83 | 0.88 | 0.85 |
| Gradient Boosting | 94.4% | 0.90 | 0.72 | 0.80 |

These are the saved results in the [notebook](customer_churn_prediction.ipynb), not a new experiment. The test set contains 570 rows, of which 89 churned. A majority-class prediction would be 84.4% accurate and miss every churn. Random Forest had the highest churn F1 in this run; XGBoost had slightly higher recall.

The notebook applies SMOTE to training data for the Random Forest and XGBoost classification comparison, while Gradient Boosting uses the original training set. A stricter follow-up would compare the same preprocessing and tuning protocol for every model, then evaluate on an independent or later-period holdout. The published results do not establish production performance.

## Open or run

Open the [saved notebook](customer_churn_prediction.ipynb) to inspect code and charts without installing anything. For an interactive run:

```bash
git clone https://github.com/rangane90/Customer-Churn-Prediction.git
cd Customer-Churn-Prediction
python -m pip install pandas matplotlib seaborn scikit-learn imbalanced-learn xgboost notebook
python -m notebook customer_churn_prediction.ipynb
```

The notebook reads [Customer Churn.csv](Customer%20Churn.csv) from the current directory. The precise upstream dataset version was not recorded in the original repo.

**Author:** Amit Vasant Rangane

## License
This project is open-source and available under the MIT License.
