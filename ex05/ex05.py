from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# data
housing = fetch_california_housing()
X, y = housing['data'], housing['target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, shuffle=True, random_state=43)

# 5 pipelines
models = {
    'Linear Regression': LinearRegression(),
    'SVM': SVR(),
    'Decision Tree': DecisionTreeRegressor(random_state=43),
    'Random Forest': RandomForestRegressor(random_state=43),
    'Gradient Boosting': GradientBoostingRegressor(random_state=43)
}

for name, model in models.items():
    pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('model', model)
    ])
    pipe.fit(X_train, y_train)

    y_pred_train = pipe.predict(X_train)
    y_pred_test = pipe.predict(X_test)

    print(f"~~~\n{name}\n")
    print("TRAIN")
    print("r2 score:       ", r2_score(y_train, y_pred_train))
    print("MAE:            ", mean_absolute_error(y_train, y_pred_train))
    print("MSE:            ", mean_squared_error(y_train, y_pred_train))
    print("\nTEST")
    print("r2 score:       ", r2_score(y_test, y_pred_test))
    print("MAE:            ", mean_absolute_error(y_test, y_pred_test))
    print("MSE:            ", mean_squared_error(y_test, y_pred_test))
    print("~~~\n")
