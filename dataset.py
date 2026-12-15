from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

X, y = fetch_openml("credit-g", version=1, as_frame=True, return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=0)

# print(X.head(1).T) # Flips to show columns
# print(X.dtypes)
# print(X.isna().sum())
# print(X.describe())
print(X.describe(include="category").T)
print(X.describe())
print(y.value_counts())

# Conclusion: Use One-Hot Encoder for categories, No imputation since no na, and then compare logistic regression to random forest classifier