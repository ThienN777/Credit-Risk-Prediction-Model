from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
import pandas as pd

X, y = fetch_openml("credit-g", version=1, as_frame=True, return_X_y=True)
y = (y == "bad").astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=0)

nums = X_train.select_dtypes(include="number").columns
cats = X_train.select_dtypes(exclude="number").columns

preprocessing = ColumnTransformer([
    ("nums", StandardScaler(), nums),
    ("cats", OneHotEncoder(handle_unknown="ignore"), cats),
])

# Logistic Regression Model
def LogisticRegressionModel():

    print("Running Logistic Regression Model..")

    lr_pipe = make_pipeline(preprocessing, LogisticRegression(class_weight="balanced"))

    lr_result = cross_validate(lr_pipe, X_train, y_train, scoring=["recall", "precision", "f1", "roc_auc"])

    for metric in ["recall", "precision", "f1", "roc_auc"]:
        print(f"{metric}: {lr_result[f'test_{metric}'].mean():.3f}")

def RandomForestClassifierModel():

    print("Running RandomForestClassifier Model..")

    rf_pipe = make_pipeline(preprocessing, RandomForestClassifier(random_state=0, class_weight="balanced"))

    rf_result = cross_validate(rf_pipe, X_train, y_train, scoring=["recall", "precision", "f1", "roc_auc"])

    for metric in ["recall", "precision", "f1", "roc_auc"]:
            print(f"{metric}: {rf_result[f'test_{metric}'].mean():.3f}")

def main():
    LogisticRegressionModel()
    RandomForestClassifierModel()

if __name__ == "__main__":
    main()