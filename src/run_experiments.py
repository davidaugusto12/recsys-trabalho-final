from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.baseline import GlobalMeanBaseline
from src.data_loader import load_fold
from src.metrics import evaluate_predictions
from src.user_knn import UserKNN
from src.regularized_svd import RegularizedSVD


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = PROJECT_ROOT / "results" / "tables"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"


def build_summary(
    results: pd.DataFrame,
    group_columns: list[str],
    metric_columns: list[str],
) -> pd.DataFrame:
    """Calcula média e desvio padrão das métricas por grupo."""
    summary_rows = []

    for group_values, group_data in results.groupby(group_columns):
        if not isinstance(group_values, tuple):
            group_values = (group_values,)

        row = dict(zip(group_columns, group_values))

        for metric in metric_columns:
            row[f"{metric}_mean"] = group_data[metric].mean()
            row[f"{metric}_std"] = group_data[metric].std()

        summary_rows.append(row)

    return pd.DataFrame(summary_rows)


def evaluate_global_mean_baseline() -> pd.DataFrame:
    """Avalia o baseline de média global nos cinco folds oficiais."""
    results = []

    for fold_number in range(1, 6):
        train, test = load_fold(fold_number)

        model = GlobalMeanBaseline().fit(train)
        predictions = model.predict_dataframe(test)

        metrics = evaluate_predictions(
            y_true=test["rating"].to_numpy(),
            y_pred=predictions,
        )

        results.append(
            {
                "model": "Global Mean Baseline",
                "fold": fold_number,
                "train_ratings": len(train),
                "test_ratings": len(test),
                "global_mean": model.global_mean,
                **metrics,
            }
        )

    results_df = pd.DataFrame(results)

    summary_df = build_summary(
        results=results_df,
        group_columns=["model"],
        metric_columns=["rmse", "mae", "coverage"],
    )

    results_df.to_csv(
        TABLES_DIR / "baseline_folds.csv",
        index=False,
        encoding="utf-8",
    )

    summary_df.to_csv(
        TABLES_DIR / "baseline_summary.csv",
        index=False,
        encoding="utf-8",
    )

    print("\n=== Baseline de Média Global ===")
    print(summary_df.to_string(index=False))

    return summary_df


def evaluate_user_knn(
    neighbor_values: tuple[int, ...] = (10, 20, 40, 60, 80),
) -> pd.DataFrame:
    """Avalia User-based KNN para diferentes quantidades de vizinhos."""
    results = []

    for fold_number in range(1, 6):
        train, test = load_fold(fold_number)

        for n_neighbors in neighbor_values:
            print(
                f"Avaliando User-based KNN | "
                f"fold={fold_number} | k={n_neighbors}"
            )

            model = UserKNN(n_neighbors=n_neighbors).fit(train)
            predictions = model.predict_dataframe(test)

            metrics = evaluate_predictions(
                y_true=test["rating"].to_numpy(),
                y_pred=predictions,
            )

            results.append(
                {
                    "model": "User-based KNN",
                    "fold": fold_number,
                    "n_neighbors": n_neighbors,
                    "train_ratings": len(train),
                    "test_ratings": len(test),
                    "neighbor_coverage": model.last_neighbor_coverage,
                    **metrics,
                }
            )

    results_df = pd.DataFrame(results)

    summary_df = build_summary(
        results=results_df,
        group_columns=["model", "n_neighbors"],
        metric_columns=[
            "rmse",
            "mae",
            "coverage",
            "neighbor_coverage",
        ],
    ).sort_values("n_neighbors")

    results_df.to_csv(
        TABLES_DIR / "user_knn_folds.csv",
        index=False,
        encoding="utf-8",
    )

    summary_df.to_csv(
        TABLES_DIR / "user_knn_summary.csv",
        index=False,
        encoding="utf-8",
    )

    plt.figure(figsize=(8, 5))
    plt.errorbar(
        summary_df["n_neighbors"],
        summary_df["rmse_mean"],
        yerr=summary_df["rmse_std"],
        marker="o",
        capsize=4,
    )
    plt.title("Influência de k no RMSE do User-based KNN")
    plt.xlabel("Número de vizinhos (k)")
    plt.ylabel("RMSE médio")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "user_knn_hyperparameter_rmse.png", dpi=300)
    plt.close()

    print("\n=== User-based KNN ===")
    print(summary_df.to_string(index=False))

    return summary_df

def evaluate_regularized_svd(
    factor_values: tuple[int, ...] = (10, 20, 40),
    n_epochs: int = 30,
    learning_rate: float = 0.01,
    regularization: float = 0.05,
) -> pd.DataFrame:
    """Avalia o Regularized SVD para diferentes quantidades de fatores."""
    results = []

    for fold_number in range(1, 6):
        train, test = load_fold(fold_number)

        for n_factors in factor_values:
            print(
                f"Avaliando Regularized SVD | "
                f"fold={fold_number} | fatores={n_factors}"
            )

            model = RegularizedSVD(
                n_factors=n_factors,
                n_epochs=n_epochs,
                learning_rate=learning_rate,
                regularization=regularization,
            ).fit(train)

            predictions = model.predict_dataframe(test)

            metrics = evaluate_predictions(
                y_true=test["rating"].to_numpy(),
                y_pred=predictions,
            )

            results.append(
                {
                    "model": "Regularized SVD",
                    "fold": fold_number,
                    "n_factors": n_factors,
                    "n_epochs": n_epochs,
                    "learning_rate": learning_rate,
                    "regularization": regularization,
                    "train_ratings": len(train),
                    "test_ratings": len(test),
                    "training_rmse_final": model.training_rmse[-1],
                    **metrics,
                }
            )

    results_df = pd.DataFrame(results)

    summary_df = build_summary(
        results=results_df,
        group_columns=["model", "n_factors"],
        metric_columns=[
            "rmse",
            "mae",
            "coverage",
            "training_rmse_final",
        ],
    ).sort_values("n_factors")

    results_df.to_csv(
        TABLES_DIR / "regularized_svd_folds.csv",
        index=False,
        encoding="utf-8",
    )

    summary_df.to_csv(
        TABLES_DIR / "regularized_svd_summary.csv",
        index=False,
        encoding="utf-8",
    )

    plt.figure(figsize=(8, 5))
    plt.errorbar(
        summary_df["n_factors"],
        summary_df["rmse_mean"],
        yerr=summary_df["rmse_std"],
        marker="o",
        capsize=4,
    )
    plt.title("Influência dos fatores latentes no RMSE do Regularized SVD")
    plt.xlabel("Número de fatores latentes")
    plt.ylabel("RMSE médio")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        FIGURES_DIR / "regularized_svd_hyperparameter_rmse.png",
        dpi=300,
    )
    plt.close()

    print("\n=== Regularized SVD ===")
    print(summary_df.to_string(index=False))

    return summary_df

def main() -> None:
    """Executa todos os experimentos disponíveis no projeto."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    evaluate_global_mean_baseline()
    evaluate_user_knn()
    evaluate_regularized_svd()


if __name__ == "__main__":
    main()