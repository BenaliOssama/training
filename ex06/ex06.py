import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV

# data — no manual split, GridSearchCV handles it
housing = fetch_california_housing()
X, y = housing['data'], housing['target']

# Question 1: Grid Search
parameters = {
    'n_estimators': [10, 50, 75],
    'max_depth': [3, 5, 7],
    'min_samples_leaf': [10, 20, 30]
}

rf = RandomForestRegressor()
gridsearch = GridSearchCV(rf,
                          parameters,
                          cv=[(np.arange(18576), np.arange(18576, 20640))],
                          n_jobs=-1)
gridsearch.fit(X, y)

# Question 2: best model function
def select_model_verbose(gs):
    return gs.best_estimator_, gs.best_params_, gs.best_score_

model, best_params, best_score = select_model_verbose(gridsearch)
print("Best params:", best_params)
print("Best score:", best_score)
print("CV results:", gridsearch.cv_results_)

# Question 3: predict on new point
new_point = np.array([[3.2031, 52., 5.47761194, 1.07960199, 910., 2.26368159, 37.85, -122.26]])
print("Prediction on new point:", model.predict(new_point))
