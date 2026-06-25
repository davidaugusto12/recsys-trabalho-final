from collections.abc import Sequence

import numpy as np


def _to_numpy(values: Sequence[float]) -> np.ndarray:
    """Converte uma sequência de valores em um array NumPy unidimensional."""
    return np.asarray(values, dtype=float).reshape(-1)


def _validate_inputs(
    y_true: Sequence[float],
    y_pred: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Valida se valores reais e previstos possuem o mesmo tamanho."""
    true_values = _to_numpy(y_true)
    predicted_values = _to_numpy(y_pred)

    if true_values.size != predicted_values.size:
        raise ValueError(
            "y_true e y_pred devem possuir a mesma quantidade de elementos."
        )

    if true_values.size == 0:
        raise ValueError("Não é possível calcular métricas para listas vazias.")

    return true_values, predicted_values


def coverage(y_pred: Sequence[float]) -> float:
    """
    Calcula a proporção de previsões válidas.

    Uma previsão é considerada válida quando possui valor numérico finito.
    O resultado fica entre 0 e 1.
    """
    predicted_values = _to_numpy(y_pred)

    if predicted_values.size == 0:
        return 0.0

    return float(np.isfinite(predicted_values).mean())


def mae(
    y_true: Sequence[float],
    y_pred: Sequence[float],
) -> float:
    """
    Calcula o Mean Absolute Error usando somente previsões válidas.
    """
    true_values, predicted_values = _validate_inputs(y_true, y_pred)

    valid_mask = np.isfinite(predicted_values)

    if not valid_mask.any():
        raise ValueError("Não existem previsões válidas para calcular o MAE.")

    absolute_errors = np.abs(true_values[valid_mask] - predicted_values[valid_mask])
    return float(absolute_errors.mean())


def rmse(
    y_true: Sequence[float],
    y_pred: Sequence[float],
) -> float:
    """
    Calcula o Root Mean Squared Error usando somente previsões válidas.
    """
    true_values, predicted_values = _validate_inputs(y_true, y_pred)

    valid_mask = np.isfinite(predicted_values)

    if not valid_mask.any():
        raise ValueError("Não existem previsões válidas para calcular o RMSE.")

    squared_errors = (true_values[valid_mask] - predicted_values[valid_mask]) ** 2
    return float(np.sqrt(squared_errors.mean()))


def evaluate_predictions(
    y_true: Sequence[float],
    y_pred: Sequence[float],
) -> dict[str, float]:
    """
    Retorna todas as métricas usadas na avaliação dos algoritmos.
    """
    return {
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "coverage": coverage(y_pred),
    }