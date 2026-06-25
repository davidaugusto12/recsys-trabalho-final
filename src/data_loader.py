from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "ml-100k"

RATINGS_COLUMNS = ["user_id", "item_id", "rating", "timestamp"]


def load_ratings() -> pd.DataFrame:
    """
    Carrega o arquivo completo de avaliações do MovieLens 100k.

    Returns:
        DataFrame com usuário, item, nota e timestamp.
    """
    ratings_path = DATA_DIR / "u.data"

    if not ratings_path.exists():
        raise FileNotFoundError(
            f"Arquivo não encontrado: {ratings_path}. "
            "Baixe e extraia o MovieLens 100k em data/raw."
        )

    ratings = pd.read_csv(
        ratings_path,
        sep="\t",
        names=RATINGS_COLUMNS,
        encoding="latin-1",
    )

    return ratings


def load_fold(fold_number: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Carrega um fold oficial do MovieLens 100k.

    Args:
        fold_number: Número do fold, entre 1 e 5.

    Returns:
        Uma tupla contendo DataFrames de treino e teste.
    """
    if fold_number not in range(1, 6):
        raise ValueError("fold_number deve estar entre 1 e 5.")

    train_path = DATA_DIR / f"u{fold_number}.base"
    test_path = DATA_DIR / f"u{fold_number}.test"

    train = pd.read_csv(
        train_path,
        sep="\t",
        names=RATINGS_COLUMNS,
        encoding="latin-1",
    )

    test = pd.read_csv(
        test_path,
        sep="\t",
        names=RATINGS_COLUMNS,
        encoding="latin-1",
    )

    return train, test