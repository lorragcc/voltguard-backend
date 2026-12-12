"""Responsável pela auditoria automatizada das métricas do modelo LFP."""

from typing import Dict
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from ml.predictor import DEFAULT_THRESHOLD


class Avaliador:
    """Calcula métricas padrão de classificação binária sobre conjuntos de validação."""

    @staticmethod
    def avaliar_modelo(
        modelo,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        limiar_decisao: float = DEFAULT_THRESHOLD,
    ) -> Dict[str, float]:
        """Retorna acurácia, precisão, recall e F1-score aplicando o limiar calibrado."""
        x_arr = X_test.values if hasattr(X_test, "values") else X_test

        if hasattr(modelo, "predict_proba"):
            probs = modelo.predict_proba(x_arr)[:, 1]
            y_pred = (probs >= limiar_decisao).astype(int)
        else:
            y_pred = modelo.predict(x_arr)

        return {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        }
