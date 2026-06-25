from __future__ import annotations

import numpy as np
import pandas as pd


class RegularizedSVD:
    """
    Fatoração de matrizes com regularização, vieses de usuário e item
    e treinamento por Stochastic Gradient Descent (SGD).

    A previsão segue a fórmula:

        r_hat(u, i) = global_mean + user_bias[u] + item_bias[i]
                      + dot(user_factors[u], item_factors[i])
    """

    def __init__(
        self,
        n_factors: int = 20,
        n_epochs: int = 30,
        learning_rate: float = 0.01,
        regularization: float = 0.05,
        random_state: int = 42,
        rating_min: float = 1.0,
        rating_max: float = 5.0,
    ) -> None:
        if n_factors < 1:
            raise ValueError("n_factors deve ser maior que zero.")

        if n_epochs < 1:
            raise ValueError("n_epochs deve ser maior que zero.")

        if learning_rate <= 0:
            raise ValueError("learning_rate deve ser maior que zero.")

        if regularization < 0:
            raise ValueError("regularization não pode ser negativa.")

        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.learning_rate = learning_rate
        self.regularization = regularization
        self.random_state = random_state
        self.rating_min = rating_min
        self.rating_max = rating_max

        self.global_mean: float | None = None
        self.user_bias: np.ndarray | None = None
        self.item_bias: np.ndarray | None = None
        self.user_factors: np.ndarray | None = None
        self.item_factors: np.ndarray | None = None

        self.user_to_index: dict[int, int] = {}
        self.item_to_index: dict[int, int] = {}

        self.training_rmse: list[float] = []

    def fit(self, train_ratings: pd.DataFrame) -> "RegularizedSVD":
        """Treina o modelo usando avaliações de treino."""
        required_columns = {"user_id", "item_id", "rating"}

        if not required_columns.issubset(train_ratings.columns):
            raise ValueError(
                "O DataFrame de treino deve conter user_id, item_id e rating."
            )

        if train_ratings.empty:
            raise ValueError("O conjunto de treino não pode estar vazio.")

        self.global_mean = float(train_ratings["rating"].mean())

        user_ids = np.sort(train_ratings["user_id"].unique())
        item_ids = np.sort(train_ratings["item_id"].unique())

        self.user_to_index = {
            int(user_id): index for index, user_id in enumerate(user_ids)
        }
        self.item_to_index = {
            int(item_id): index for index, item_id in enumerate(item_ids)
        }

        user_indices = train_ratings["user_id"].map(
            self.user_to_index
        ).to_numpy(dtype=int)

        item_indices = train_ratings["item_id"].map(
            self.item_to_index
        ).to_numpy(dtype=int)

        ratings = train_ratings["rating"].to_numpy(dtype=float)

        n_users = len(user_ids)
        n_items = len(item_ids)

        rng = np.random.default_rng(self.random_state)

        self.user_bias = np.zeros(n_users, dtype=float)
        self.item_bias = np.zeros(n_items, dtype=float)

        self.user_factors = rng.normal(
            loc=0.0,
            scale=0.1,
            size=(n_users, self.n_factors),
        )

        self.item_factors = rng.normal(
            loc=0.0,
            scale=0.1,
            size=(n_items, self.n_factors),
        )

        self.training_rmse = []

        for _ in range(self.n_epochs):
            squared_error_sum = 0.0
            shuffled_indices = rng.permutation(len(ratings))

            for rating_index in shuffled_indices:
                user_index = user_indices[rating_index]
                item_index = item_indices[rating_index]
                true_rating = ratings[rating_index]

                user_vector = self.user_factors[user_index].copy()
                item_vector = self.item_factors[item_index].copy()

                prediction = (
                    self.global_mean
                    + self.user_bias[user_index]
                    + self.item_bias[item_index]
                    + np.dot(user_vector, item_vector)
                )

                error = true_rating - prediction
                squared_error_sum += error**2

                self.user_bias[user_index] += self.learning_rate * (
                    error - self.regularization * self.user_bias[user_index]
                )

                self.item_bias[item_index] += self.learning_rate * (
                    error - self.regularization * self.item_bias[item_index]
                )

                self.user_factors[user_index] += self.learning_rate * (
                    error * item_vector
                    - self.regularization * user_vector
                )

                self.item_factors[item_index] += self.learning_rate * (
                    error * user_vector
                    - self.regularization * item_vector
                )

            epoch_rmse = float(
                np.sqrt(squared_error_sum / len(ratings))
            )

            self.training_rmse.append(epoch_rmse)

        return self

    def _check_is_fitted(self) -> None:
        """Verifica se o modelo foi treinado."""
        required_attributes = [
            self.global_mean,
            self.user_bias,
            self.item_bias,
            self.user_factors,
            self.item_factors,
        ]

        if any(attribute is None for attribute in required_attributes):
            raise RuntimeError("O modelo precisa ser treinado antes da previsão.")

    def predict(self, user_id: int, item_id: int) -> float:
        """Prevê a nota de um usuário para um item."""
        self._check_is_fitted()

        prediction = float(self.global_mean)

        user_index = self.user_to_index.get(int(user_id))
        item_index = self.item_to_index.get(int(item_id))

        if user_index is not None:
            prediction += self.user_bias[user_index]

        if item_index is not None:
            prediction += self.item_bias[item_index]

        if user_index is not None and item_index is not None:
            prediction += float(
                np.dot(
                    self.user_factors[user_index],
                    self.item_factors[item_index],
                )
            )

        return float(
            np.clip(prediction, self.rating_min, self.rating_max)
        )

    def predict_dataframe(self, test_ratings: pd.DataFrame) -> np.ndarray:
        """Gera previsões para cada linha do conjunto de teste."""
        self._check_is_fitted()

        required_columns = {"user_id", "item_id"}

        if not required_columns.issubset(test_ratings.columns):
            raise ValueError(
                "O DataFrame de teste deve conter user_id e item_id."
            )

        user_indices = test_ratings["user_id"].map(
            self.user_to_index
        ).fillna(-1).to_numpy(dtype=int)

        item_indices = test_ratings["item_id"].map(
            self.item_to_index
        ).fillna(-1).to_numpy(dtype=int)

        predictions = np.full(
            shape=len(test_ratings),
            fill_value=self.global_mean,
            dtype=float,
        )

        known_users = user_indices >= 0
        known_items = item_indices >= 0
        known_pairs = known_users & known_items

        predictions[known_users] += self.user_bias[user_indices[known_users]]
        predictions[known_items] += self.item_bias[item_indices[known_items]]

        predictions[known_pairs] += np.sum(
            self.user_factors[user_indices[known_pairs]]
            * self.item_factors[item_indices[known_pairs]],
            axis=1,
        )

        return np.clip(predictions, self.rating_min, self.rating_max)