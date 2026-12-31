from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder

class AgeByModel(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.enc_ = OneHotEncoder(handle_unknown="ignore", min_frequency=5)
        self.enc_.fit(X[["model"]])
        self.mean_, self.std_ = X["car_age"].mean(), X["car_age"].std()
        return self

    def transform(self, X):
        age = ((X["car_age"] - self.mean_) / self.std_).to_numpy()[:, None]
        return self.enc_.transform(X[["model"]]).multiply(age).tocsr()