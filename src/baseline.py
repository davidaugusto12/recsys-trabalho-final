import numpy as np
import pandas as pd


class GlobalMeanBaseline:
    """
    Modelo baseline que prevê a média global das notas de treino
    para qualquer par usuário-item.
    """

    def __init__(self) -> None:
        self.global_mean: float | None = None

    def fit(self, train_ratings: pd.DataFrame) -> "GlobalMeanBaseline":
        """
        Calcula a média global das avaliações do conjunto de treino.
        """
        if train_ratings.empty:
            raise ValueError("O conjunto de treino não pode estar vazio.")

        self.global_mean = float(train_ratings["rating"].mean())
        return self

    def predict(self, user_id: int, item_id: int) -> float:
        """
        Retorna a média global, sem usar informações específicas
        do usuário ou do item.
        """
        _ = user_id, item_id

        if self.global_mean is None:
            raise RuntimeError("O modelo precisa ser treinado antes da previsão.")

        return self.global_mean

    def predict_dataframe(self, test_ratings: pd.DataFrame) -> np.ndarray:
        """
        Gera uma previsão para cada avaliação no conjunto de teste.
        """
        if self.global_mean is None:
            raise RuntimeError("O modelo precisa ser treinado antes da previsão.")

        return np.full(
            shape=len(test_ratings),
            fill_value=self.global_mean,
            dtype=float,
        )