from __future__ import annotations

import numpy as np
import pandas as pd


class UserKNN:
    """
    Filtragem colaborativa user-based usando similaridade de cosseno
    entre avaliações centralizadas pela média de cada usuário.
    """

    def __init__(
        self,
        n_neighbors: int = 40,
        min_similarity: float = 1e-12,
        rating_min: float = 1.0,
        rating_max: float = 5.0,
    ) -> None:
        if n_neighbors < 1:
            raise ValueError("n_neighbors deve ser maior que zero.")

        self.n_neighbors = n_neighbors
        self.min_similarity = min_similarity
        self.rating_min = rating_min
        self.rating_max = rating_max

        self.global_mean: float | None = None
        self.user_means: np.ndarray | None = None
        self.rating_matrix: np.ndarray | None = None
        self.similarity_matrix: np.ndarray | None = None
        self.neighbor_order: np.ndarray | None = None

        self.user_to_index: dict[int, int] = {}
        self.item_to_index: dict[int, int] = {}

        self.last_neighbor_coverage: float | None = None

    def fit(self, train_ratings: pd.DataFrame) -> "UserKNN":
        """
        Cria a matriz usuário-item e calcula a similaridade entre usuários.
        """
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

        rating_matrix = np.full(
            shape=(len(user_ids), len(item_ids)),
            fill_value=np.nan,
            dtype=float,
        )

        user_indices = train_ratings["user_id"].map(self.user_to_index).to_numpy()
        item_indices = train_ratings["item_id"].map(self.item_to_index).to_numpy()

        rating_matrix[
            user_indices,
            item_indices,
        ] = train_ratings["rating"].to_numpy(dtype=float)

        self.rating_matrix = rating_matrix

        self.user_means = np.nanmean(rating_matrix, axis=1)
        self.user_means = np.where(
            np.isfinite(self.user_means),
            self.user_means,
            self.global_mean,
        )

        centered_ratings = rating_matrix - self.user_means[:, np.newaxis]
        centered_ratings = np.nan_to_num(centered_ratings, nan=0.0)

        norms = np.linalg.norm(centered_ratings, axis=1)

        normalized_ratings = np.divide(
            centered_ratings,
            norms[:, np.newaxis],
            out=np.zeros_like(centered_ratings),
            where=norms[:, np.newaxis] > 0,
        )

        similarity_matrix = normalized_ratings @ normalized_ratings.T
        similarity_matrix[~np.isfinite(similarity_matrix)] = 0.0

        np.fill_diagonal(similarity_matrix, 0.0)

        self.similarity_matrix = similarity_matrix
        self.neighbor_order = np.argsort(-similarity_matrix, axis=1)

        return self

    def _check_is_fitted(self) -> None:
        """Verifica se o modelo já foi treinado."""
        required_attributes = [
            self.global_mean,
            self.user_means,
            self.rating_matrix,
            self.similarity_matrix,
            self.neighbor_order,
        ]

        if any(attribute is None for attribute in required_attributes):
            raise RuntimeError("O modelo precisa ser treinado antes da previsão.")

    def _predict_with_details(
        self,
        user_id: int,
        item_id: int,
    ) -> tuple[float, bool]:
        """
        Retorna a previsão e informa se ela utilizou vizinhos colaborativos.
        """
        self._check_is_fitted()

        user_index = self.user_to_index.get(int(user_id))
        item_index = self.item_to_index.get(int(item_id))

        if user_index is None or item_index is None:
            return float(self.global_mean), False

        user_mean = float(self.user_means[user_index])

        candidate_indices = self.neighbor_order[user_index]
        candidate_similarities = self.similarity_matrix[
            user_index,
            candidate_indices,
        ]
        candidate_ratings = self.rating_matrix[candidate_indices, item_index]

        valid_neighbors = (
            np.isfinite(candidate_ratings)
            & (candidate_similarities > self.min_similarity)
        )

        if not valid_neighbors.any():
            return float(np.clip(user_mean, self.rating_min, self.rating_max)), False

        neighbor_indices = candidate_indices[valid_neighbors][: self.n_neighbors]
        similarities = candidate_similarities[valid_neighbors][: self.n_neighbors]
        neighbor_ratings = self.rating_matrix[neighbor_indices, item_index]

        neighbor_means = self.user_means[neighbor_indices]
        neighbor_residuals = neighbor_ratings - neighbor_means

        prediction = user_mean + (
            np.dot(similarities, neighbor_residuals) / np.sum(similarities)
        )

        prediction = float(np.clip(prediction, self.rating_min, self.rating_max))

        return prediction, True

    def predict(self, user_id: int, item_id: int) -> float:
        """Prevê a nota de um usuário para um item."""
        prediction, _ = self._predict_with_details(user_id, item_id)
        return prediction

    def predict_dataframe(self, test_ratings: pd.DataFrame) -> np.ndarray:
        """
        Gera previsões para todas as linhas do DataFrame de teste.

        A propriedade last_neighbor_coverage registra a proporção das
        previsões feitas efetivamente a partir de vizinhos colaborativos.
        """
        required_columns = {"user_id", "item_id"}

        if not required_columns.issubset(test_ratings.columns):
            raise ValueError(
                "O DataFrame de teste deve conter user_id e item_id."
            )

        predictions = []
        neighbor_predictions = 0

        for user_id, item_id in test_ratings[
            ["user_id", "item_id"]
        ].itertuples(index=False, name=None):
            prediction, used_neighbors = self._predict_with_details(
                user_id=user_id,
                item_id=item_id,
            )

            predictions.append(prediction)
            neighbor_predictions += int(used_neighbors)

        total_predictions = len(predictions)

        self.last_neighbor_coverage = (
            neighbor_predictions / total_predictions
            if total_predictions > 0
            else 0.0
        )

        return np.asarray(predictions, dtype=float)