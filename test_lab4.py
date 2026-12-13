from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from ensemble_models import run_ensemble_experiment
from grader_contracts.ensembles import EnsembleInput

ROOT = Path(__file__).resolve().parent


def test_run_ensemble_experiment() -> None:
    frame = pd.read_csv(ROOT / "german.csv", sep=";")
    y = frame["Creditability"].astype(int)
    x = frame.drop(columns=["Creditability"])
    x_train, x_test, y_train, y_test = train_test_split(
        x.values, y.values, test_size=0.2, random_state=42, stratify=y
    )
    result = run_ensemble_experiment(
        EnsembleInput(x_train, y_train, x_test, y_test, random_seed=42)
    )
    assert result.model_name
    assert result.probabilities.shape == (len(y_test),)
    assert result.predictions.shape == (len(y_test),)
    assert 0.0 <= result.roc_auc <= 1.0
    assert result.roc_auc > 0.75


if __name__ == "__main__":
    test_run_ensemble_experiment()
    print("All tests passed")
