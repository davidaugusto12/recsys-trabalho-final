from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.data_loader import load_ratings


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
TABLES_DIR = PROJECT_ROOT / "results" / "tables"


def save_summary(ratings: pd.DataFrame) -> None:
    """Gera uma tabela com estatísticas gerais da base."""
    total_ratings = len(ratings)
    total_users = ratings["user_id"].nunique()
    total_items = ratings["item_id"].nunique()
    total_possible = total_users * total_items

    density = total_ratings / total_possible
    sparsity = 1 - density

    summary = pd.DataFrame(
        {
            "metric": [
                "Total de avaliações",
                "Total de usuários",
                "Total de itens",
                "Nota mínima",
                "Nota máxima",
                "Nota média",
                "Avaliações médias por usuário",
                "Avaliações médias por item",
                "Densidade da matriz usuário-item",
                "Esparsidade da matriz usuário-item",
            ],
            "value": [
                total_ratings,
                total_users,
                total_items,
                ratings["rating"].min(),
                ratings["rating"].max(),
                round(ratings["rating"].mean(), 4),
                round(total_ratings / total_users, 2),
                round(total_ratings / total_items, 2),
                round(density * 100, 4),
                round(sparsity * 100, 4),
            ],
        }
    )

    output_path = TABLES_DIR / "dataset_summary.csv"
    summary.to_csv(output_path, index=False, encoding="utf-8")

    print("\nResumo da base:")
    print(summary.to_string(index=False))
    print(f"\nTabela salva em: {output_path}")


def plot_rating_distribution(ratings: pd.DataFrame) -> None:
    """Gera um gráfico com a distribuição das notas."""
    counts = ratings["rating"].value_counts().sort_index()

    plt.figure(figsize=(8, 5))
    plt.bar(counts.index.astype(str), counts.values)
    plt.title("Distribuição das avaliações")
    plt.xlabel("Nota")
    plt.ylabel("Quantidade de avaliações")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    output_path = FIGURES_DIR / "rating_distribution.png"
    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Gráfico salvo em: {output_path}")


def plot_ratings_per_user(ratings: pd.DataFrame) -> None:
    """Gera um histograma de avaliações por usuário."""
    ratings_per_user = ratings.groupby("user_id").size()

    plt.figure(figsize=(8, 5))
    plt.hist(ratings_per_user, bins=30)
    plt.title("Distribuição de avaliações por usuário")
    plt.xlabel("Quantidade de avaliações feitas")
    plt.ylabel("Quantidade de usuários")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    output_path = FIGURES_DIR / "ratings_per_user.png"
    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Gráfico salvo em: {output_path}")


def plot_ratings_per_item(ratings: pd.DataFrame) -> None:
    """Gera um histograma de avaliações por item."""
    ratings_per_item = ratings.groupby("item_id").size()

    plt.figure(figsize=(8, 5))
    plt.hist(ratings_per_item, bins=30)
    plt.title("Distribuição de avaliações por item")
    plt.xlabel("Quantidade de avaliações recebidas")
    plt.ylabel("Quantidade de itens")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    output_path = FIGURES_DIR / "ratings_per_item.png"
    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Gráfico salvo em: {output_path}")


def main() -> None:
    """Executa a análise exploratória da base MovieLens 100k."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    ratings = load_ratings()

    print(f"Formato da base: {ratings.shape}")
    print("\nPrimeiras avaliações:")
    print(ratings.head())

    save_summary(ratings)
    plot_rating_distribution(ratings)
    plot_ratings_per_user(ratings)
    plot_ratings_per_item(ratings)


if __name__ == "__main__":
    main()