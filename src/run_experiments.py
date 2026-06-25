from pathlib import Path

import pandas as pd

from src.baseline import GlobalMeanBaseline
from src.data_loader import load_fold
from src.metrics import evaluate_predictions


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = PROJECT_ROOT / "results" / "tables"


def evaluate_global_mean_baseline() -> None:
    """
    Avalia o baseline de média global nos cinco folds do MovieLens 100k.
    """
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    results = []

    for fold_number in range(1, 6):
        train, test = load_fold(fold_number)

        model = GlobalMeanBaseline()
        model.fit(train)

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
                "global_mean": round(model.global_mean, 4),
                **metrics,
            }
        )

    results_df = pd.DataFrame(results)

    summary_df = (
        results_df[["rmse", "mae", "coverage"]]
        .agg(["mean", "std"])
        .T.reset_index()
        .rename(columns={"index": "metric"})
    )

    summary_df.insert(0, "model", "Global Mean Baseline")

    fold_path = TABLES_DIR / "baseline_folds.csv"
    summary_path = TABLES_DIR / "baseline_summary.csv"

    results_df.to_csv(fold_path, index=False, encoding="utf-8")
    summary_df.to_csv(summary_path, index=False, encoding="utf-8")

    print("\nResultados por fold:")
    print(results_df.to_string(index=False))

    print("\nResumo do baseline:")
    print(summary_df.to_string(index=False))

    print(f"\nTabela por fold salva em: {fold_path}")
    print(f"Resumo salvo em: {summary_path}")


if __name__ == "__main__":
    evaluate_global_mean_baseline()