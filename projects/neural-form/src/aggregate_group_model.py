"""Fit one group-average FlyVis-to-EEG model after participant runs finish.

Each participant's EEG channels are z-scored across training images, then
averaged per image. This makes the target a group-mean response in channel-wise
standard-deviation units; it does not average separately fitted coefficients.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from config import RESULTS_DIR, RANDOM_SEED
from src.full_training import (
    ALPHA_GRID,
    _category_folds,
    _fit_linear_ridge,
    _metrics,
    _select_ridge_alpha,
)


def _save_metrics_figure(folds: list[dict], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ["Mean channel Pearson r", "Mean channel R²", "MSE"]
    keys = ["mean_channel_pearson_r", "mean_channel_r2", "mean_squared_error"]
    fold_ids = np.arange(1, len(folds) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), constrained_layout=True)
    for axis, label, key in zip(axes, labels, keys):
        axis.plot(fold_ids, [fold["cross_validated"][key] for fold in folds],
                  marker="o", linewidth=2, color="#6c5ce7", label="Group model")
        axis.plot(fold_ids, [fold["mean_baseline"][key] for fold in folds],
                  marker="s", linewidth=1.8, color="#888888", label="Train-mean baseline")
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set_title(label)
        axis.set_xlabel("Held-out category fold")
        axis.set_xticks(fold_ids)
        axis.grid(axis="y", alpha=0.25)
        axis.legend(frameon=False, fontsize=8)
    fig.suptitle("Group-average EEG prediction across category-held-out folds")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def run() -> dict:
    result_dir = RESULTS_DIR / "full_training"
    predictions_path = result_dir / "full_training_predictions.npz"
    if not predictions_path.exists():
        raise FileNotFoundError(
            f"{predictions_path} is missing; wait for all participant runs to finish."
        )

    with np.load(predictions_path, allow_pickle=False) as saved:
        image_ids = saved["image_ids"].astype(str)
        subject_keys = sorted(
            key.removesuffix("_actual")
            for key in saved.files
            if key.startswith("sub_") and key.endswith("_actual")
        )
        if len(subject_keys) != 10:
            raise RuntimeError(f"Expected 10 completed participants, found {len(subject_keys)}.")
        participant_targets = [saved[f"{key}_actual"].astype(np.float32) for key in subject_keys]

    # Align participant response scales before computing the group-average target.
    y_means = np.stack([np.nanmean(y, axis=0, dtype=np.float64) for y in participant_targets]).astype(np.float32)
    y_scales = np.stack([np.nanstd(y, axis=0, dtype=np.float64) for y in participant_targets]).astype(np.float32)
    y_scales[y_scales < 1e-8] = 1.0
    normalized_targets = [(y - mean) / scale for y, mean, scale in zip(participant_targets, y_means, y_scales)]
    target_stack = np.stack(normalized_targets)
    participant_counts = np.sum(np.all(np.isfinite(target_stack), axis=2), axis=0)
    group_y = np.full(participant_targets[0].shape, np.nan, dtype=np.float32)
    for image_idx in range(len(group_y)):
        present = np.all(np.isfinite(target_stack[:, image_idx, :]), axis=1)
        if np.any(present):
            group_y[image_idx] = target_stack[present, image_idx, :].mean(axis=0)

    with np.load(RESULTS_DIR / "features" / "train_flyvis_projected.npz", allow_pickle=False) as cache:
        cached_ids = cache["image_ids"].astype(str)
        x = cache["features"].astype(np.float32)
    if not np.array_equal(image_ids, cached_ids):
        raise RuntimeError("Prediction and FlyVis feature image ordering does not match.")

    checkpoint = result_dir / "checkpoints" / "sub-01.npz"
    with np.load(checkpoint, allow_pickle=False) as saved:
        categories = saved["categories"].astype(str)
    if len(categories) != len(group_y):
        raise RuntimeError("Category labels are misaligned.")

    valid_images = np.all(np.isfinite(group_y), axis=1) & (categories != "")
    x = x[valid_images]
    group_y = group_y[valid_images]
    categories = categories[valid_images]
    participant_counts = participant_counts[valid_images]
    if len(group_y) == 0:
        raise RuntimeError("No images have both group EEG targets and category labels.")

    cv_pred = np.full_like(group_y, np.nan, dtype=np.float32)
    baseline_pred = np.full_like(group_y, np.nan, dtype=np.float32)
    fold_reports = []
    for fold_idx, (train_idx, val_idx) in enumerate(_category_folds(categories)):
        alpha, inner_losses = _select_ridge_alpha(
            x[train_idx], group_y[train_idx], categories[train_idx], seed=RANDOM_SEED + fold_idx
        )
        x_mean, x_scale, y_mean, y_scale, weights = _fit_linear_ridge(
            x[train_idx], group_y[train_idx], alpha
        )
        cv_pred[val_idx] = (((x[val_idx] - x_mean) / x_scale) @ weights) * y_scale + y_mean
        baseline_pred[val_idx] = group_y[train_idx].mean(axis=0)
        fold_reports.append({
            "selected_alpha": alpha,
            "inner_alpha_mse": inner_losses,
            "cross_validated": _metrics(group_y[val_idx], cv_pred[val_idx]),
            "mean_baseline": _metrics(group_y[val_idx], baseline_pred[val_idx]),
        })

    final_alpha, alpha_losses = _select_ridge_alpha(x, group_y, categories, seed=RANDOM_SEED + 5)
    x_mean, x_scale, y_mean, y_scale, weights = _fit_linear_ridge(x, group_y, final_alpha)
    model_path = result_dir / "models" / "flyvis_to_eeg_group_mean.npz"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        model_path,
        x_mean=x_mean,
        x_scale=x_scale,
        y_mean=y_mean,
        y_scale=y_scale,
        weights=weights,
        alpha=np.asarray(final_alpha),
        participant_y_means=y_means,
        participant_y_scales=y_scales,
        contributors_per_image=participant_counts,
        participant_count=np.asarray(len(subject_keys)),
        target_definition=np.asarray("mean of participant-wise channel-z-scored EEG"),
    )

    metrics = _metrics(group_y, cv_pred)
    baseline_metrics = _metrics(group_y, baseline_pred)
    report = {
        "model": "single ridge model trained on participant-wise normalized group-mean EEG",
        "participants": subject_keys,
        "n_images": int(len(image_ids)),
        "n_images_used": int(len(group_y)),
        "n_images_without_group_target": int(len(image_ids) - len(group_y)),
        "contributors_per_image_min": int(participant_counts.min()),
        "contributors_per_image_max": int(participant_counts.max()),
        "flyvis_projection_dimensions": int(x.shape[1]),
        "eeg_dimensions": int(group_y.shape[1]),
        "target_definition": "For each image and EEG channel, average participant responses after z-scoring each participant/channel across training images.",
        "validation": "5-fold category-held-out outer CV with 3-fold category-held-out inner alpha selection; training images only.",
        "selected_final_alpha": final_alpha,
        "final_alpha_inner_mse": alpha_losses,
        "cross_validated": metrics,
        "mean_baseline": baseline_metrics,
        "folds": fold_reports,
        "model_file": str(model_path.name),
        "metrics_figure": "group_model_metrics.png",
        "interpretation": "Predicts group-average EEG responses while viewing images; it does not decode mental imagery or demonstrate cross-dataset neural equivalence.",
    }
    (result_dir / "group_model_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _save_metrics_figure(fold_reports, result_dir / "group_model_metrics.png")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run()
