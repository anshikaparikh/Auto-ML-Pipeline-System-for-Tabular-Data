from sklearn.linear_model import LogisticRegression, LinearRegression,Ridge,Lasso
from sklearn.tree import DecisionTreeClassifier,DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier,RandomForestRegressor,GradientBoostingClassifier,GradientBoostingRegressor
from sklearn.svm import SVR,SVC
from sklearn.neighbors import KNeighborsClassifier,KNeighborsRegressor
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    r2_score, mean_absolute_error, mean_squared_error
)

classification_models={
    "Logistic Regression":LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(),
    "Gradient Boosting": GradientBoostingClassifier(),
    "SVM": SVC(),
    "KNN": KNeighborsClassifier(),
}

regression_models={
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(),
    "Lasso Regression": Lasso(),
    "Decision Tree Regressor": DecisionTreeRegressor(),
    "Random Forest Regressor": RandomForestRegressor(),
    "Gradient Boosting Regressor": GradientBoostingRegressor(),
    "SVR": SVR(),
    "KNN Regressor": KNeighborsRegressor(),
}

def train_model(model_name,x_train,y_train,x_test,y_test,problem_type):
    if(problem_type=='Classification'):
        model=classification_models[model_name]
        model.fit(x_train,y_train)
        preds=model.predict(x_test)
        metrics = {
            "Accuracy": accuracy_score(y_test, preds),
            "Precision": precision_score(y_test, preds, average="weighted", zero_division=0),
            "Recall": recall_score(y_test, preds, average="weighted", zero_division=0),
            "F1-Score": f1_score(y_test, preds, average="weighted", zero_division=0),
        }
        try:
            if len(set(y_test)) == 2:
                probs = model.predict_proba(x_test)[:, 1]
                metrics["ROC-AUC"] = roc_auc_score(y_test, probs)
        except:
            pass
    else:
        model=regression_models[model_name]
        model.fit(x_train,y_train)
        preds=model.predict(x_test)
        metrics = {
            "R² Score": r2_score(y_test, preds),
            "MAE": mean_absolute_error(y_test, preds),
            "MSE": mean_squared_error(y_test, preds),
            "RMSE": mean_squared_error(y_test, preds, squared=False),
        }
    return model, metrics

def hyperparameter_tuning(model_name, param_grid, X_train, y_train, method='grid', problem_type="Classification"):
    """Hyperparameter tuning with GridSearchCV or RandomizedSearchCV"""
    if problem_type == "Classification":
        model = classification_models[model_name]
        scoring = 'accuracy'
    else:
        model = regression_models[model_name]
        scoring = 'r2'

    if method == 'grid':
        search = GridSearchCV(model, param_grid, scoring=scoring, cv=3, n_jobs=-1)
    else:
        search = RandomizedSearchCV(model, param_grid, scoring=scoring, cv=3, n_jobs=-1, n_iter=10, random_state=42)

    search.fit(X_train, y_train)

    return search.best_estimator_, search.best_params_, search.best_score_