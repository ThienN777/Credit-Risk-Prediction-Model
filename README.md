# Credit-Risk-Prediction-Model

I use a practice dataset from fetch_openml called credit-g, to predict whether or not a certain person is approved for loan or not.

Bad Credit is marked as a positive (1), and good credit is marked as a negative (0).
I used a 75/25 train/test split on the dataset, and preprocessed it with StandardScalar and OneHotEncoder.

I used Logistic Regression and RandomForestClassifier as the models, and here are the results:

Model	            Class weights	Recall	Precision	F1	    ROC AUC
Logistic regression	balanced	    0.689	0.512	    0.586	0.774
Random forest	    balanced	    0.569	0.579	    0.571	0.793

Logistic Regression seemed to yield better results:

Recall - Around 69% of the bad applicants were denied, while the other 31% of the bad applicants were approved.
Precision - Around 51% of the applicants that were denied were actually bad, while the other 49% that were denied were actually good.
F1 - Harmonic Mean of Recall and Precision, with results pulled towards the lower one (precision in this case)
ROC AUC - 77% of the time, picking a randomly good and bad applicant will rank them correctly.


## Next steps
Feature Engineer some optimized columns in the dataset
Tune logistic regression with RandomizedSearchCV
Evaluate the final model on the test set once and add a confusion matrix

## Run it
pip install -r requirements.txt
python main.py

## Notes

dataset.py is used as a way of exploring the dataset and configuring it.