import numpy as np

class LinearRegression:
    def __init__(self):
        self.beta = None
        self.n = None
        self.d = None

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)


        # add intercept column 
        X = np.hstack([np.ones((X.shape[0], 1)), X])

        self.n = X.shape[0]
        self.d = X.shape[1] - 1

        # OLS solution
        self.beta = np.linalg.solve(X.T @ X, X.T @ y)
        return self

    def predict(self, X):
        X = np.asarray(X)
       
        X = np.hstack([np.ones((X.shape[0], 1)), X])
        return X @ self.beta

    def sse(self, X, y):
        y = np.asarray(y)
        e = y - self.predict(X)
        return float((e.T @ e).item())

    def sample_variance(self, X, y):
        return self.sse(X, y) / (self.n - self.d - 1)

    def standard_deviation(self, X, y):
        return float(np.sqrt(self.sample_variance(X, y)))

    def rmse(self, X, y):
        return float(np.sqrt(self.sse(X, y) / self.n))
