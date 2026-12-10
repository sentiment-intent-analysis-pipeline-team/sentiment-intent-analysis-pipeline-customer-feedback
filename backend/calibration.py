"""Temperature scaling for the many-class topic model.

scikit-learn's calibrator needs every class to appear in the calibration data.
Temperature scaling learns a single number, so it does not: the model's scores
are divided by T before the softmax. T is chosen to minimise log-loss.
The predicted label never changes, only the confidence.
"""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax


class TemperatureScaled:
    def __init__(self, model, temperature=1.0):
        self.model = model
        self.temperature = temperature
        self.classes_ = model.classes_

    def fit(self, X, y):
        scores = self.model.decision_function(X)
        index = {c: i for i, c in enumerate(self.classes_)}
        target = np.array([index[label] for label in y])

        def loss(log_t):
            logp = log_softmax(scores / np.exp(log_t), axis=1)
            return -logp[np.arange(len(target)), target].mean()

        self.temperature = float(np.exp(minimize_scalar(loss, bounds=(-4, 4), method="bounded").x))
        return self

    def predict_proba(self, X):
        return softmax(self.model.decision_function(X) / self.temperature, axis=1)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
