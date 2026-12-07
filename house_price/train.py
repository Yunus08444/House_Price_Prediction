"""Train, compare and save the model.

    python -m house_price.train

Every candidate is scored with cross-validation on the training part; the one
with the lowest RMSE is saved. The test part is used only for the final report.
"""

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use('Agg')  # no GUI needed: the plot is written to a file
import matplotlib.pyplot as plt  # noqa: E402
import sklearn  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from .data import DATA_PATH, ROOT, load_dataset  # noqa: E402
from .model import (  # noqa: E402
    METRICS_PATH,
    MODEL_PATH,
    RANDOM_STATE,
    build_pipeline,
    candidates,
    cross_validated_rmse,
    evaluate,
    save,
)

PLOT_PATH = ROOT / 'static' / 'predictions.png'


def train(data_path=DATA_PATH, model_path=MODEL_PATH, metrics_path=METRICS_PATH,
          plot_path=PLOT_PATH, models=None, folds=3, log=print):
    X, y = load_dataset(data_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE,
    )

    results, fitted = [], {}
    for name, estimator in (models or candidates()).items():
        started = time.perf_counter()
        pipeline = build_pipeline(estimator)
        cv_rmse = cross_validated_rmse(pipeline, X_train, y_train, folds=folds)
        pipeline.fit(X_train, y_train)
        fitted[name] = pipeline
        results.append({'model': name, 'cv_rmse': cv_rmse, **evaluate(pipeline, X_test, y_test)})
        log(f'{name:<18} CV RMSE {cv_rmse:>7,}  test R2 {results[-1]["r2"]:.3f}  '
            f'({time.perf_counter() - started:.1f}s)')

    best = min(results, key=lambda row: row['cv_rmse'])
    pipeline = fitted[best['model']]
    metrics = {
        'best_model': best['model'],
        'test': {key: best[key] for key in ('r2', 'rmse', 'mae')},
        'models': results,
        'train_rows': len(X_train),
        'test_rows': len(X_test),
        'sklearn_version': sklearn.__version__,
    }
    save(pipeline, metrics, model_path, metrics_path)
    if plot_path:
        plot_predictions(y_test, pipeline.predict(X_test), best, plot_path)

    log(f'Saved {best["model"]} to {model_path}')
    return pipeline, metrics


def plot_predictions(actual, predicted, best, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(actual / 1000, predicted / 1000, alpha=0.25, s=8)
    low, high = actual.min() / 1000, actual.max() / 1000
    ax.plot([low, high], [low, high], 'r--', lw=1.5, label='perfect prediction')
    ax.set_xlabel('Actual median value, $k')
    ax.set_ylabel('Predicted, $k')
    ax.set_title(f'{best["model"]} on the test set (R² = {best["r2"]:.2f})')
    ax.legend(loc='upper left')
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--data', type=Path, default=DATA_PATH)
    parser.add_argument('--model', type=Path, default=MODEL_PATH)
    parser.add_argument('--metrics', type=Path, default=METRICS_PATH)
    args = parser.parse_args()
    train(args.data, args.model, args.metrics)


if __name__ == '__main__':
    main()
