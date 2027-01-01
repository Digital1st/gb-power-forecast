"""Step 3 - TRAIN: one network, three outputs (price, P(spike), P(negative))."""
import joblib
import keras
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler

from .config import H, MAX_EPOCHS, NEG, SEED, SPIKE_MULT
from .features import anchor


def squash(y):
    return np.arcsinh(y / 50.0)               # tames spikes, still allows negative prices


def unsquash(z):
    return 50.0 * np.sinh(z)


def labels(X, Y):
    y = Y.to_numpy()
    return {"spike": (y > SPIKE_MULT * X[["p_med336"]].to_numpy()).astype("float32"),
            "neg": (y < NEG).astype("float32")}


def build_network(n_features):
    """Swap this function to try another network, e.g. a ternary one."""
    L, reg = keras.layers, keras.regularizers.L2(1e-4)
    inp = L.Input(shape=(n_features,))
    x = L.Dropout(0.1)(inp)
    for units in (256, 128):
        x = L.Dropout(0.35)(L.Dense(units, activation="gelu", kernel_regularizer=reg)(x))
    m = keras.Model(inp, {"price": L.Dense(H, name="price")(x),
                          "spike": L.Dense(H, activation="sigmoid", name="spike")(x),
                          "neg": L.Dense(H, activation="sigmoid", name="neg")(x)})
    m.compile(optimizer=keras.optimizers.Adam(1e-3),
              loss={"price": "mse", "spike": "binary_crossentropy", "neg": "binary_crossentropy"},
              loss_weights={"price": 1.0, "spike": 0.5, "neg": 0.5})
    return m


def calibrate(q, a):
    """a > 1 makes probabilities bolder, a < 1 makes them softer."""
    q = np.clip(q, 1e-6, 1 - 1e-6)
    return q ** a / (q ** a + (1 - q) ** a)


class Forecaster:
    """The network plus what it needs to run: columns, medians, scaler, calibration."""

    def __init__(self, net=None, prep=None):
        self.net, self.prep = net, prep

    def _inputs(self, X):
        X = X.reindex(columns=self.prep["columns"]).fillna(self.prep["median"])
        return self.prep["scaler"].transform(X).astype("float32")

    @staticmethod
    def _targets(X, Y):
        return {"price": (squash(Y.to_numpy()) - squash(anchor(X))).astype("float32"), **labels(X, Y)}

    def fit(self, X, Y, X_val=None, Y_val=None, epochs=MAX_EPOCHS):
        """Train and return the best number of epochs."""
        keras.utils.set_random_seed(SEED)
        median = X.median()
        self.prep = {"columns": list(X.columns), "median": median, "scaler": StandardScaler().fit(X.fillna(median)),
                     "calibration": {"spike": 1.0, "neg": 1.0}}
        self.net = build_network(X.shape[1])
        if X_val is None:
            self.net.fit(self._inputs(X), self._targets(X, Y), epochs=epochs, batch_size=256, verbose=0)
            return epochs
        hist = self.net.fit(self._inputs(X), self._targets(X, Y), epochs=epochs, batch_size=256, verbose=2,
                            validation_data=(self._inputs(X_val), self._targets(X_val, Y_val)),
                            callbacks=[keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True),
                                       keras.callbacks.ReduceLROnPlateau(patience=4, factor=0.5)])
        raw, truth = self.net.predict(self._inputs(X_val), verbose=0), labels(X_val, Y_val)
        for k, t in truth.items():
            if 0 < t.mean() < 1:
                self.prep["calibration"][k] = float(minimize_scalar(
                    lambda a: log_loss(t.ravel(), calibrate(raw[k].astype(float), a).ravel()),
                    bounds=(0.3, 4.0), method="bounded").x)
        return int(np.argmin(hist.history["val_loss"])) + 1

    def predict(self, X):
        out, cal = self.net.predict(self._inputs(X), verbose=0), self.prep["calibration"]
        return {"price": unsquash(out["price"].astype(float) + squash(anchor(X))),
                **{k: calibrate(out[k].astype(float), cal[k]) for k in ("spike", "neg")}}

    def save(self, folder):
        self.net.save(folder / "network.keras")
        joblib.dump(self.prep, folder / "prep.joblib")

    @classmethod
    def load(cls, folder):
        return cls(keras.models.load_model(folder / "network.keras"), joblib.load(folder / "prep.joblib"))
