# Training & Evaluation

Machine learning model evaluation using regression and classification metrics, model comparison, and hyperparameter tuning with Grid Search.

## Setup

```bash
python -m venv ex00
source ex00/bin/activate
pip install -r ex00/requirements.txt
```

## Exercises

| File | Description |
|------|-------------|
| `ex01/ex01.py` | Mean Squared Error with sklearn.metrics |
| `ex02/ex02.py` | Accuracy with sklearn.metrics |
| `ex03/ex03.py` | Regression metrics: R2, MAE, MSE on California Housing |
| `ex04/ex04.py` | Classification metrics: F1, accuracy, precision, recall, ROC AUC + confusion matrix |
| `ex05/ex05.py` | Model comparison: Linear Regression, SVM, Decision Tree, Random Forest, Gradient Boosting |
| `ex06/ex06.py` | Grid Search with RandomForestRegressor on California Housing |

## Usage

Run each exercise from its directory:

```bash
cd ex01 && python ex01.py
cd ex02 && python ex02.py
cd ex03 && python ex03.py
cd ex04 && python ex04.py
cd ex05 && python ex05.py
cd ex06 && python ex06.py
```

## Dependencies

- Python >= 3.9
- numpy
- pandas
- matplotlib
- scikit-learn
- jupyter
