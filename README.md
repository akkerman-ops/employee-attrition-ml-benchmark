# Employee Attrition ML Benchmark

Academic project by Arystan Ardakuly (Ардақұлы Арыстан), Applied Machine Learning.

Compare an interpretable logistic-regression baseline with shallow and deep neural networks, and examine the trade-off between finding employee departures and generating false alerts.

## Data and method

- Public **synthetic** Employee Attrition & HR Analytics 2026 dataset: 5,000 records; 17.9% positive class. These are not company personnel records.
- Source: https://www.kaggle.com/datasets/uditjain13/employee-attrition-and-hr-analytics-2026
- Stratified 60/20/20 train/validation/test split; seed 42.
- Train-only imputation, scaling and categorical encoding; 71 encoded inputs.
- Compare learning rates, network architectures, class weighting and decision thresholds. Select settings on validation before final test evaluation.

## Saved test results

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| Logistic regression | 0.333 | 0.793 | 0.469 | 0.803 |
| NN | 0.333 | 0.782 | 0.467 | 0.799 |
| DNN | 0.334 | 0.793 | 0.470 | 0.779 |

The validation-selected recommendation is logistic regression. At the selected 0.15 threshold, it identifies 142 of 179 positive cases on the 1,000-record test partition, with 285 false positives. High recall therefore comes with a substantial review workload. Extra network depth does not yield a consistent advantage.

## Reproduce

1. Create a Python 3.12 environment and install `pip install -r requirements.txt`.
2. Download `employee_attrition_hr_2026.csv` from the source above and place it beside the notebook. Raw data is deliberately excluded from this repository; check the source terms before redistribution.
3. Run `jupyter lab`, open `employee_attrition.ipynb`, and run all cells in order.

Keras uses the PyTorch backend, configured before import. The notebook includes outputs from the original execution; `results/` contains the saved comparisons and figures. Packaging did not retrain the models. Exact results can vary by library versions and hardware.

## Limits

Synthetic cross-sectional labels have no documented future prediction horizon. Associations are not causal findings. There is no external validation or production deployment, and the model should not be used for real employment decisions on the strength of this exercise.
