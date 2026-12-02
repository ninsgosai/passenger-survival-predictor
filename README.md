# Passenger Survival Predictor

A Gaussian Naive Bayes model for survival on the Kaggle Titanic training table. The notebook `passenger_survival_model.ipynb` was executed with seed 42. A view link is in `COLAB_LINK.txt`.

## Data

`titanic.csv` has 891 passengers. Age is missing for 177, cabin for 687, and embarkation port for 2. Cabin, passenger id, name, and ticket are not used as predictors. Age is filled with the training median, 28.5 years. The two missing ports are filled with S, the training mode. Class, sex, and port are one-hot encoded inside the training pipeline.

Women survived at 74.2 percent and men at 18.9 percent. First class survived at 63.0 percent and third class at 24.2 percent.

## Test result

The split is 80 percent training and 20 percent test, stratified. On 179 held-out passengers:

- Accuracy 0.7765, against 0.6145 for always predicting death.
- Confusion matrix: 91 correct deaths, 19 false survival calls, 21 missed survivors, 48 survivors found.
- Survival precision 0.7164, recall 0.6957, F1 0.7059, ROC AUC 0.8300.

Fare, sex, and class are not independent given survival, so the Naive Bayes probability is an approximation.

## Technology stack

- Python 3
- Pandas
- scikit-learn
- Matplotlib

## Run

```bash
pip install pandas scikit-learn matplotlib
```

Open `passenger_survival_model.ipynb` from this folder so `titanic.csv` is found.
