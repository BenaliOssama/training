from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# data
housing = fetch_california_housing()
X, y = housing['data'], housing['target']

# split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, shuffle=True, random_state=13)

# pipeline
pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler()),
    ('lr', LinearRegression())
])
pipe.fit(X_train, y_train)

# Question 1: predictions
y_pred_train = pipe.predict(X_train)
y_pred_test = pipe.predict(X_test)
print("10 first values Train:", y_pred_train[:10])
print("10 first values Test:", y_pred_test[:10])

# Question 2: metrics
print("\nr2 on the train set:", r2_score(y_train, y_pred_train))
print("MAE on the train set: ", mean_absolute_error(y_train, y_pred_train))
print("MSE on the train set: ", mean_squared_error(y_train, y_pred_train))

print("\nr2 on the test set: ", r2_score(y_test, y_pred_test))
print("MAE on the test set: ", mean_absolute_error(y_test, y_pred_test))
print("MSE on the test set: ", mean_squared_error(y_test, y_pred_test))
