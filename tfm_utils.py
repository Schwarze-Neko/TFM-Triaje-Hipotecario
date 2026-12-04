"""Utilidades compartidas del TFM: variables, preprocesado y red neuronal."""
import os
import tempfile

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder, StandardScaler,
                                   TargetEncoder)

TRAMOS_LTV = [-np.inf, 60, 80, 90, 95, 100, np.inf]
NOMBRES_LTV = ["<=60", "60-80", "80-90", "90-95", "95-100", ">100"]


def a_texto(serie):
    """Convierte una columna de códigos en texto ('1', '31'...), con 'ausente' para los nulos."""
    if pd.api.types.is_numeric_dtype(serie):
        serie = pd.to_numeric(serie, errors="coerce").round().astype("Int64")
    return serie.astype("string").fillna("ausente").astype(object)


def crear_variables(df, categoricas):
    """Variables nuevas que no se aprenden de los datos (se pueden calcular fila a fila)."""
    d = df.copy()
    ingresos = d["income"].where(d["income"] > 0) * 1000          # income viene en miles de $
    d["ratio_prestamo_ingresos"] = (d["loan_amount"] / ingresos).astype("float32")
    d["ltv_tramo"] = pd.cut(d["combined_loan_to_value_ratio"], TRAMOS_LTV, labels=NOMBRES_LTV)
    for c in set(categoricas) | {"ltv_tramo"}:
        if c in d.columns:
            d[c] = a_texto(d[c])
    return d


def log_positivo(X):
    """Logaritmo que tolera ceros y negativos (los lleva a 0 antes)."""
    return np.log1p(np.clip(np.asarray(X, dtype="float64"), 0, None))


class Recortador(TransformerMixin, BaseEstimator):
    """Recorta cada columna a los percentiles [inferior, superior] aprendidos en fit."""

    def __init__(self, inferior=0.01, superior=0.99):
        self.inferior = inferior
        self.superior = superior

    def fit(self, X, y=None):
        X = np.asarray(X, dtype="float64")
        self.limites_ = np.nanquantile(X, [self.inferior, self.superior], axis=0)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype="float64"), self.limites_[0], self.limites_[1])

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = [f"x{i}" for i in range(self.n_features_in_)]
        return np.asarray(input_features, dtype=object)


def construir_preprocesador(numericas, dinero, categoricas, alta_cardinalidad, semilla=42):
    """Pipeline de preprocesado. Todo lo que aprende (percentiles, medianas, categorías,
    tasas por entidad y condado) lo aprende SOLO de los datos con los que se ajusta."""
    numerico = Pipeline([
        ("recortar", Recortador()),
        ("imputar", SimpleImputer(strategy="median", add_indicator=True)),
        ("escalar", StandardScaler()),
    ])
    monetario = Pipeline([
        ("recortar", Recortador()),
        ("log", FunctionTransformer(log_positivo, feature_names_out="one-to-one")),
        ("imputar", SimpleImputer(strategy="median", add_indicator=True)),
        ("escalar", StandardScaler()),
    ])
    categorico = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=200,
                               sparse_output=False, dtype=np.float32)
    codificacion_objetivo = TargetEncoder(target_type="binary", random_state=semilla)
    return ColumnTransformer([
        ("num", numerico, numericas),
        ("dinero", monetario, dinero),
        ("cat", categorico, categoricas),
        ("te", codificacion_objetivo, alta_cardinalidad),
    ])


class RedNeuronal(ClassifierMixin, BaseEstimator):
    """Perceptrón multicapa de Keras con interfaz de scikit-learn."""

    def __init__(self, capas=(128, 64), dropout=0.2, tasa_aprendizaje=1e-3, epocas=30,
                 tamano_lote=2048, paciencia=3, semilla=42):
        self.capas = capas
        self.dropout = dropout
        self.tasa_aprendizaje = tasa_aprendizaje
        self.epocas = epocas
        self.tamano_lote = tamano_lote
        self.paciencia = paciencia
        self.semilla = semilla

    def fit(self, X, y):
        import keras
        import tensorflow as tf
        tf.get_logger().setLevel("ERROR")        # silencia avisos internos repetitivos
        keras.utils.set_random_seed(self.semilla)
        X = np.asarray(X, dtype="float32")
        y = np.asarray(y, dtype="float32")
        orden = np.random.default_rng(self.semilla).permutation(len(X))   # barajar antes de separar validación
        X, y = X[orden], y[orden]
        capas = [keras.Input(shape=(X.shape[1],))]
        for n in self.capas:
            capas += [keras.layers.Dense(n, activation="relu"), keras.layers.Dropout(self.dropout)]
        capas.append(keras.layers.Dense(1, activation="sigmoid"))
        modelo = keras.Sequential(capas)
        modelo.compile(optimizer=keras.optimizers.Adam(self.tasa_aprendizaje),
                       loss="binary_crossentropy",
                       metrics=[keras.metrics.AUC(curve="PR", name="auc_pr")])
        parada = keras.callbacks.EarlyStopping(monitor="val_auc_pr", mode="max",
                                               patience=self.paciencia, restore_best_weights=True)
        h = modelo.fit(X, y, validation_split=0.1, epochs=self.epocas, batch_size=self.tamano_lote,
                       callbacks=[parada], verbose=0)
        self.modelo_ = modelo
        self.historial_ = h.history
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = X.shape[1]
        return self

    def predict_proba(self, X):
        p = self.modelo_.predict(np.asarray(X, dtype="float32"), batch_size=8192, verbose=0).ravel()
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    # Keras no se guarda con pickle directamente: se convierte a bytes con su formato propio
    def __getstate__(self):
        estado = super().__getstate__()
        if "modelo_" in estado:
            with tempfile.TemporaryDirectory() as d:
                ruta = os.path.join(d, "red.keras")
                estado["modelo_"].save(ruta)
                with open(ruta, "rb") as f:
                    estado["modelo_"] = f.read()
        return estado

    def __setstate__(self, estado):
        if isinstance(estado.get("modelo_"), bytes):
            import keras
            with tempfile.TemporaryDirectory() as d:
                ruta = os.path.join(d, "red.keras")
                with open(ruta, "wb") as f:
                    f.write(estado["modelo_"])
                estado["modelo_"] = keras.models.load_model(ruta)
        super().__setstate__(estado)
