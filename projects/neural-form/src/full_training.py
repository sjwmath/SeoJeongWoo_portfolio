"""Full THINGS-EEG2 training pipeline with bounded local storage.

Uses all 16,540 official training images and all 10 participants. EEG recordings
are downloaded and removed one run at a time. FlyVis features are computed once
per image and stored after a seeded random projection to keep the cache compact.
"""

from __future__ import annotations

import io
import json
import re
import time
import zipfile
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import requests
from PIL import Image

from config import BASE_URL, DATA_DIR, EEG_TMAX, EEG_TMIN, RESULTS_DIR, RANDOM_SEED
from src.preprocessing import prepare_eeg_raw

N_IMAGES = 16_540
N_SUBJECTS = 10
SESSIONS = range(1, 5)
RUNS = range(1, 6)
N_PROJECTION = 512
ALPHA_GRID = (0.01, 0.1, 1.0, 10.0, 100.0)
TIMEOUT = (30, 180)
HTTP_RETRIES = 5
RETRYABLE_HTTP_STATUS = {429, 500, 502, 503, 504}


def _canonical_columns(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame.columns = [re.sub(r"[^a-z0-9]", "", str(c).lower()) for c in frame.columns]
    return frame


def _get_with_retries(url: str, *, stream: bool = False) -> requests.Response:
    for attempt in range(HTTP_RETRIES):
        response = None
        try:
            response = requests.get(url, stream=stream, timeout=TIMEOUT)
            response.raise_for_status()
            return response
        except requests.HTTPError as exc:
            if response is not None:
                response.close()
            status = exc.response.status_code if exc.response is not None else None
            if status not in RETRYABLE_HTTP_STATUS or attempt == HTTP_RETRIES - 1:
                raise
        except requests.RequestException:
            if response is not None:
                response.close()
            if attempt == HTTP_RETRIES - 1:
                raise
        time.sleep(min(30, 2 ** attempt))
    raise RuntimeError(f"Request retries exhausted for {url}")


def _download(url: str, target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size:
        return target
    partial = target.with_suffix(target.suffix + ".part")
    try:
        with _get_with_retries(url, stream=True) as response:
            with partial.open("wb") as output:
                for chunk in response.iter_content(1024 * 1024):
                    if chunk:
                        output.write(chunk)
        partial.replace(target)
    except Exception:
        partial.unlink(missing_ok=True)
        raise
    return target


def _read_tsv_url(url: str) -> pd.DataFrame:
    with _get_with_retries(url) as response:
        return pd.read_csv(io.StringIO(response.text), sep="\t")


def _train_id(value: object) -> str | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    try:
        number = int(float(text))
    except ValueError:
        text = Path(text).stem.lower()
        return text if text.startswith("stim-train") else None
    if not 1 <= number <= N_IMAGES:
        return None
    return f"stim-train{number:05d}"


def _archive_member_stem(member: str) -> str:
    return Path(member).stem.lower().removesuffix("_image")


def _build_image_lookup(stimuli: pd.DataFrame, archive: zipfile.ZipFile) -> dict[str, str]:
    table = _canonical_columns(stimuli)
    if not {"stimulusid", "filename"}.issubset(table.columns):
        raise RuntimeError(f"Unexpected stimuli.tsv columns: {stimuli.columns.tolist()}")
    by_stem: dict[str, str] = {}
    for member in archive.namelist():
        if Path(member).suffix.lower() in {".jpg", ".jpeg", ".png"}:
            by_stem.setdefault(_archive_member_stem(member), member)
    result: dict[str, str] = {}
    for _, row in table.iterrows():
        image_id = _train_id(row["stimulusid"])
        filename = Path(str(row["filename"])).stem.lower().removesuffix("_image")
        # In NEMAR v1.1.1 the ZIP stores original THINGS filenames while
        # stimuli.tsv's `filename` column stores the generated stimulus ID.
        # The description carries the original filename needed to join them.
        description = str(row.get("description", ""))
        original = re.search(r'original filename\s+"([^"]+)"', description, flags=re.IGNORECASE)
        if original:
            filename = Path(original.group(1)).stem.lower()
        if image_id and filename in by_stem:
            result[image_id] = by_stem[filename]
    if len(result) < N_IMAGES:
        raise RuntimeError(
            f"Only {len(result):,}/{N_IMAGES:,} training image IDs map to files in the archive. "
            "Refusing to silently train on an incomplete set."
        )
    return result


def _load_gray_from_zip(archive: zipfile.ZipFile, member: str, size: int = 64) -> np.ndarray:
    with archive.open(member) as stream:
        image = Image.open(stream).convert("L").resize((size, size), Image.Resampling.BILINEAR)
        return np.asarray(image, dtype=np.float32) / 255.0


class FlyVisProjector:
    """Run the pretrained FlyVis visual network and retain a compact projection."""

    def __init__(self, frames: int = 20, dt: float = 0.01, dimensions: int = N_PROJECTION,
                 seed: int = RANDOM_SEED):
        # datamate's default writer tries to unlink an HDF5 file while its
        # handle is still open. Linux permits that; Windows raises WinError 32.
        # Close the file through a context manager on Windows before training.
        if __import__("sys").platform == "win32":
            import h5py
            import datamate.directory as datamate_directory

            def _windows_safe_write_h5(path: Path, value: np.ndarray) -> None:
                path.parent.mkdir(parents=True, exist_ok=True)
                with h5py.File(path, libver="latest", mode="w") as handle:
                    handle.create_dataset("data", data=np.asarray(value))
                    handle.swmr_mode = True

            datamate_directory._write_h5 = _windows_safe_write_h5

        import flyvis
        import torch
        from flyvis.datasets.rendering import BoxEye

        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dt = dt
        self.frames = frames
        self.dimensions = dimensions
        self.receptor = BoxEye(extent=15, kernel_size=13)
        model_path = flyvis.results_dir / "flow/0000/000"
        if not model_path.exists():
            raise FileNotFoundError("FlyVis pretrained model missing. Run `flyvis download-pretrained` first.")
        self.network = flyvis.NetworkView(model_path).init_network().to(self.device)
        self.projection = None
        self.seed = seed

    def transform(self, image: np.ndarray) -> np.ndarray:
        torch = self.torch
        frame = torch.as_tensor(image, dtype=torch.float32)[None, None]
        rendered = torch.as_tensor(self.receptor(frame), dtype=torch.float32, device=self.device)
        if rendered.ndim != 4 or rendered.shape[0] != 1:
            raise RuntimeError(f"Unexpected BoxEye output shape {tuple(rendered.shape)}")
        movie = rendered[0].repeat(self.frames, 1, 1)
        state = self.network.fade_in_state(1.0, self.dt, movie[[0]])
        with torch.no_grad():
            activity = self.network.simulate(movie[None], self.dt, initial_state=state)
        activity = np.asarray(activity.detach().cpu() if hasattr(activity, "detach") else activity)
        if activity.ndim != 3 or activity.shape[0] != 1:
            raise RuntimeError(f"Unexpected FlyVis activity shape {activity.shape}")
        feature = np.nan_to_num(activity[0, self.frames // 2:].mean(axis=0), nan=0.0).astype(np.float32)
        if self.projection is None:
            rng = np.random.default_rng(self.seed)
            self.projection = (rng.standard_normal((len(feature), self.dimensions), dtype=np.float32)
                               / np.sqrt(self.dimensions))
        elif len(feature) != self.projection.shape[0]:
            raise RuntimeError("FlyVis neuron count changed during feature extraction.")
        return feature @ self.projection


def _prepare_flyvis_features(image_archive: Path, stimuli: pd.DataFrame, feature_path: Path,
                             frames: int, dt: float, projection_dims: int) -> tuple[list[str], np.ndarray]:
    feature_path.parent.mkdir(parents=True, exist_ok=True)
    if feature_path.exists():
        saved = np.load(feature_path, allow_pickle=False)
        ids = saved["image_ids"].astype(str).tolist()
        features = saved["features"]
        settings_match = ("frames" in saved and "dt" in saved
                          and int(saved["frames"]) == frames and float(saved["dt"]) == dt
                          and int(saved["projection_seed"]) == RANDOM_SEED)
        if len(ids) == N_IMAGES and features.shape == (N_IMAGES, projection_dims) and settings_match:
            print(f"FlyVis feature cache: {feature_path}")
            return ids, features
    ids = [f"stim-train{i:05d}" for i in range(1, N_IMAGES + 1)]
    partial_path = feature_path.with_name(feature_path.stem + ".partial.npy")
    progress_path = feature_path.with_name(feature_path.stem + ".progress.json")
    start_at = 0
    if partial_path.exists() and progress_path.exists():
        try:
            progress = json.loads(progress_path.read_text(encoding="utf-8"))
            if (progress.get("projection_dimensions") == projection_dims
                    and progress.get("image_count") == N_IMAGES
                    and progress.get("frames") == frames
                    and progress.get("dt") == dt
                    and progress.get("projection_seed") == RANDOM_SEED):
                start_at = max(0, min(int(progress.get("completed_images", 0)), N_IMAGES))
        except (OSError, ValueError, TypeError):
            start_at = 0
    mode = "r+" if start_at and partial_path.exists() else "w+"
    feature_memmap = np.lib.format.open_memmap(
        partial_path, mode=mode, dtype=np.float32, shape=(N_IMAGES, projection_dims)
    )
    with zipfile.ZipFile(image_archive) as archive:
        image_map = _build_image_lookup(stimuli, archive)
        encoder = FlyVisProjector(frames=frames, dt=dt, dimensions=projection_dims)
        for i in range(start_at, N_IMAGES):
            image_id = ids[i]
            feature_memmap[i] = encoder.transform(_load_gray_from_zip(archive, image_map[image_id]))
            if (i + 1) % 100 == 0 or i + 1 == N_IMAGES:
                feature_memmap.flush()
                progress_path.write_text(json.dumps({
                    "completed_images": i + 1,
                    "image_count": N_IMAGES,
                    "projection_dimensions": projection_dims,
                    "projection_seed": RANDOM_SEED,
                    "frames": frames,
                    "dt": dt,
                }), encoding="utf-8")
                print(f"FlyVis features: {i + 1:,}/{N_IMAGES:,}", flush=True)
    feature_memmap.flush()
    # Regenerate the seeded projection at inference time; save its dimensions/seed in metadata.
    np.savez_compressed(feature_path, image_ids=np.asarray(ids), features=np.asarray(feature_memmap),
                        projection_dimensions=np.asarray(projection_dims), projection_seed=np.asarray(RANDOM_SEED),
                        frames=np.asarray(frames), dt=np.asarray(dt))
    feature_memmap._mmap.close()
    partial_path.unlink(missing_ok=True)
    progress_path.unlink(missing_ok=True)
    saved = np.load(feature_path, allow_pickle=False)
    return ids, saved["features"]


def _event_columns(events: pd.DataFrame) -> tuple[str, str, str, str]:
    table = _canonical_columns(events)
    candidates = {
        "onset": ("onset",),
        "image_id": ("totimgnumber", "imgid", "imageid"),
        "trial": ("trialtype", "trial_type"),
        "category": ("categoryname", "category_name", "imgcategory", "img_category"),
    }
    selected = {}
    for key, names in candidates.items():
        match = next((name for name in names if re.sub(r"[^a-z0-9]", "", name) in table.columns), None)
        if match is None:
            raise RuntimeError(f"Events TSV is missing {key}; columns={events.columns.tolist()}")
        selected[key] = re.sub(r"[^a-z0-9]", "", match)
    return selected["onset"], selected["image_id"], selected["trial"], selected["category"]


def _run_key(subject: int, session: int, run: int) -> str:
    return f"sub-{subject:02d}_ses-{session:02d}_run-{run:02d}"


def _checkpoint_save(path: Path, sums: np.ndarray, counts: np.ndarray,
                     categories: np.ndarray, completed: set[str],
                     skipped: set[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".npz.part")
    with temporary.open("wb") as f:
        np.savez_compressed(f, sums=sums, counts=counts, categories=categories,
                            completed=np.asarray(sorted(completed)),
                            skipped=np.asarray(sorted(skipped or set())))
    # Windows may briefly lock a just-written checkpoint while the antivirus
    # scanner inspects it. Retry the atomic replacement so a transient lock
    # does not stop a multi-hour dataset run.
    for attempt in range(10):
        try:
            temporary.replace(path)
            break
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.5)


def _process_train_run(subject: int, session: int, run: int, raw_path: Path,
                       eeg_sums: np.ndarray, counts: np.ndarray,
                       categories: np.ndarray) -> None:
    stem = f"sub-{subject:02d}_ses-{session:02d}_task-train_run-{run:02d}"
    events_url = f"{BASE_URL}/sub-{subject:02d}/ses-{session:02d}/eeg/{stem}_events.tsv"
    events = _read_tsv_url(events_url)
    table = _canonical_columns(events)
    onset_col, image_col, trial_col, category_col = _event_columns(events)
    image_rows = table[table[trial_col].astype(str).str.lower().isin({"image", "stimulus"})].copy()
    image_rows["image_id"] = image_rows[image_col].map(_train_id)
    image_rows = image_rows[image_rows["image_id"].notna()].copy()
    if image_rows.empty:
        raise RuntimeError(f"No training image trials in {stem}_events.tsv")

    raw = mne.io.read_raw_bdf(raw_path, preload=True, verbose="ERROR")
    raw = prepare_eeg_raw(raw)
    sfreq = float(raw.info["sfreq"])
    onset_samples = np.round(pd.to_numeric(image_rows[onset_col], errors="raise").to_numpy() * sfreq).astype(int) + raw.first_samp
    event_array = np.column_stack((onset_samples, np.zeros(len(onset_samples), dtype=int),
                                   np.ones(len(onset_samples), dtype=int)))
    epochs = mne.Epochs(raw, event_array, event_id={"image": 1}, tmin=EEG_TMIN, tmax=EEG_TMAX,
                        baseline=None, preload=True, reject_by_annotation=True, verbose="ERROR")
    kept = image_rows.iloc[epochs.selection]
    trial_features = np.nan_to_num(epochs.get_data(copy=True)).mean(axis=-1).astype(np.float32)
    id_to_idx = {f"stim-train{i:05d}": i - 1 for i in range(1, N_IMAGES + 1)}
    for (image_id, category), vector in zip(zip(kept["image_id"].tolist(), kept[category_col].astype(str).tolist()), trial_features):
        idx = id_to_idx.get(image_id)
        if idx is None:
            continue
        eeg_sums[idx] += vector
        counts[idx] += 1
        category = category.strip()
        if category and category.lower() != "nan":
            if categories[idx] and categories[idx] != category:
                raise RuntimeError(f"Category mismatch for {image_id}: {categories[idx]} vs {category}")
            categories[idx] = category


def _fit_linear_ridge(train_x: np.ndarray, train_y: np.ndarray, alpha: float):
    x_mean = train_x.mean(axis=0, dtype=np.float64).astype(np.float32)
    x_scale = train_x.std(axis=0, dtype=np.float64).astype(np.float32)
    x_scale[x_scale < 1e-8] = 1.0
    y_mean = train_y.mean(axis=0, dtype=np.float64).astype(np.float32)
    y_scale = train_y.std(axis=0, dtype=np.float64).astype(np.float32)
    y_scale[y_scale < 1e-8] = 1.0
    x = (train_x - x_mean) / x_scale
    y = (train_y - y_mean) / y_scale
    weights = np.linalg.solve(x.T @ x + alpha * np.eye(x.shape[1], dtype=np.float32), x.T @ y)
    return x_mean, x_scale, y_mean, y_scale, weights


def _metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    channel_r = [float(np.corrcoef(y[:, i], pred[:, i])[0, 1])
                 for i in range(y.shape[1])
                 if np.std(y[:, i]) > 1e-8 and np.std(pred[:, i]) > 1e-8]
    total = np.sum((y - y.mean(axis=0)) ** 2)
    return {
        "mean_channel_pearson_r": float(np.mean(channel_r)) if channel_r else 0.0,
        "mean_channel_r2": float(1 - np.sum((y - pred) ** 2) / total) if total else 0.0,
        "mean_squared_error": float(np.mean((y - pred) ** 2)),
    }


def _category_folds(categories: np.ndarray, seed: int = RANDOM_SEED, k: int = 5):
    unique = np.unique(categories)
    if len(unique) < k:
        raise RuntimeError(f"Need at least {k} distinct categories; found {len(unique)}")
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    for held_categories in np.array_split(unique, k):
        validation = np.flatnonzero(np.isin(categories, held_categories))
        training = np.flatnonzero(~np.isin(categories, held_categories))
        yield training, validation


def _select_ridge_alpha(train_x: np.ndarray, train_y: np.ndarray,
                        train_categories: np.ndarray, seed: int) -> tuple[float, dict[str, float]]:
    """Select regularization using category-held-out folds from training data only."""
    losses = {alpha: [] for alpha in ALPHA_GRID}
    for inner_train_idx, inner_val_idx in _category_folds(train_categories, seed=seed, k=3):
        inner_x = train_x[inner_train_idx]
        inner_y = train_y[inner_train_idx]
        x_mean = inner_x.mean(axis=0, dtype=np.float64).astype(np.float32)
        x_scale = inner_x.std(axis=0, dtype=np.float64).astype(np.float32)
        x_scale[x_scale < 1e-8] = 1.0
        y_mean = inner_y.mean(axis=0, dtype=np.float64).astype(np.float32)
        y_scale = inner_y.std(axis=0, dtype=np.float64).astype(np.float32)
        y_scale[y_scale < 1e-8] = 1.0
        normalized_x = (inner_x - x_mean) / x_scale
        normalized_y = (inner_y - y_mean) / y_scale
        gram = normalized_x.T @ normalized_x
        cross = normalized_x.T @ normalized_y
        identity = np.eye(gram.shape[0], dtype=np.float32)
        val_x = (train_x[inner_val_idx] - x_mean) / x_scale
        val_y = (train_y[inner_val_idx] - y_mean) / y_scale
        for alpha in ALPHA_GRID:
            weights = np.linalg.solve(gram + alpha * identity, cross)
            prediction = val_x @ weights
            losses[alpha].append(float(np.mean((val_y - prediction) ** 2)))
    mean_losses = {str(alpha): float(np.mean(values)) for alpha, values in losses.items()}
    selected = min(ALPHA_GRID, key=lambda alpha: float(np.mean(losses[alpha])))
    return float(selected), mean_losses


def _train_subject(subject: int, x: np.ndarray, y: np.ndarray, categories: np.ndarray,
                   output_dir: Path) -> dict:
    cv_pred = np.full_like(y, np.nan, dtype=np.float32)
    baseline = np.full_like(y, np.nan, dtype=np.float32)
    fold_sizes = []
    alpha_scores = []
    for fold_idx, (train_idx, val_idx) in enumerate(_category_folds(categories)):
        alpha, inner_losses = _select_ridge_alpha(
            x[train_idx], y[train_idx], categories[train_idx], seed=RANDOM_SEED + fold_idx
        )
        fitted = _fit_linear_ridge(x[train_idx], y[train_idx], alpha)
        xm, xs, ym, ys, weights = fitted
        cv_pred[val_idx] = (((x[val_idx] - xm) / xs) @ weights) * ys + ym
        baseline[val_idx] = y[train_idx].mean(axis=0)
        fold_sizes.append({"train_images": int(len(train_idx)), "heldout_images": int(len(val_idx)),
                           "selected_alpha": alpha, "inner_alpha_mse": inner_losses})
        alpha_scores.append(alpha)
    final_alpha, final_alpha_losses = _select_ridge_alpha(
        x, y, categories, seed=RANDOM_SEED + len(fold_sizes)
    )
    final = _fit_linear_ridge(x, y, final_alpha)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / f"flyvis_to_eeg_sub-{subject:02d}.npz"
    np.savez_compressed(model_path, x_mean=final[0], x_scale=final[1], y_mean=final[2],
                        y_scale=final[3], weights=final[4], alpha=np.asarray(final_alpha),
                        projection_dimensions=np.asarray(x.shape[1]), projection_seed=np.asarray(RANDOM_SEED))
    return {
        "subject": f"sub-{subject:02d}", "n_images": int(len(x)),
        "n_distinct_categories": int(len(np.unique(categories))),
        "flyvis_projection_dimensions": int(x.shape[1]), "eeg_dimensions": int(y.shape[1]),
        "alpha": final_alpha, "alpha_grid": list(ALPHA_GRID),
        "alpha_selection": "3-fold category-grouped inner CV; selection repeated within each outer fold",
        "final_alpha_inner_mse": final_alpha_losses,
        "validation": "5-fold outer category-grouped CV; object categories held out by fold",
        "cross_validated": _metrics(y, cv_pred), "mean_baseline": _metrics(y, baseline),
        "folds": fold_sizes, "model_file": str(model_path.name),
        "interpretation": "Full official training-image split; viewed-image EEG prediction, not imagery decoding.",
    }, cv_pred, baseline


def run_full_training(frames: int = 20, dt: float = 0.01,
                      projection_dims: int = N_PROJECTION, redownload: bool = False) -> dict:
    raw_dir = DATA_DIR / "raw" / "full_train_tmp"
    stimulus_dir = DATA_DIR / "stimuli"
    result_dir = RESULTS_DIR / "full_training"
    feature_path = RESULTS_DIR / "features" / "train_flyvis_projected.npz"
    stimuli_path = stimulus_dir / "stimuli.tsv"
    archive_path = stimulus_dir / "training_images.zip"
    if redownload:
        for cached in (stimuli_path, archive_path, feature_path):
            cached.unlink(missing_ok=True)
    _download(f"{BASE_URL}/stimuli/stimuli.tsv", stimuli_path)
    if not archive_path.exists():
        urls = [f"{BASE_URL}/stimuli/training_images.zip", f"{BASE_URL}/stimuli/trainingimages.zip"]
        error = None
        for url in urls:
            try:
                _download(url, archive_path)
                break
            except requests.HTTPError as exc:
                error = exc
                archive_path.unlink(missing_ok=True)
        else:
            raise RuntimeError(f"Could not download the THINGS-EEG2 training image archive: {error}")
    stimuli = pd.read_csv(stimuli_path, sep="\t")
    ids, x = _prepare_flyvis_features(archive_path, stimuli, feature_path, frames, dt, projection_dims)
    image_index = {image_id: i for i, image_id in enumerate(ids)}

    all_reports = []
    all_predictions = {}
    all_targets = {}
    all_baselines = {}
    for subject in range(1, N_SUBJECTS + 1):
        checkpoint = result_dir / "checkpoints" / f"sub-{subject:02d}.npz"
        if checkpoint.exists():
            # Close the archive before a later checkpoint replacement. Windows
            # will reject replacing an .npz file that is still open in this process.
            with np.load(checkpoint, allow_pickle=False) as saved:
                sums = saved["sums"]
                counts = saved["counts"]
                categories = saved["categories"].astype(str)
                completed = set(saved["completed"].astype(str).tolist())
                skipped = (set(saved["skipped"].astype(str).tolist())
                           if "skipped" in saved.files else set())
        else:
            sums = np.zeros((N_IMAGES, 63), dtype=np.float32)
            counts = np.zeros(N_IMAGES, dtype=np.uint16)
            categories = np.full(N_IMAGES, "", dtype="U128")
            completed = set()
            skipped = set()
        for session in SESSIONS:
            for run in RUNS:
                key = _run_key(subject, session, run)
                if key in completed or key in skipped:
                    continue
                stem = f"sub-{subject:02d}_ses-{session:02d}_task-train_run-{run:02d}"
                bdf_url = f"{BASE_URL}/sub-{subject:02d}/ses-{session:02d}/eeg/{stem}_eeg.bdf"
                bdf_path = raw_dir / f"{stem}_eeg.bdf"
                try:
                    _download(bdf_url, bdf_path)
                    print(f"EEG: {key} ({len(completed) + len(skipped) + 1}/20 for participant)", flush=True)
                    _process_train_run(subject, session, run, bdf_path, sums, counts, categories)
                except requests.HTTPError as exc:
                    if exc.response is None or exc.response.status_code != 404:
                        raise
                    skipped.add(key)
                    _checkpoint_save(checkpoint, sums, counts, categories, completed, skipped)
                    print(f"SKIP: {key} is missing a BDF or events file (HTTP 404)", flush=True)
                else:
                    completed.add(key)
                    _checkpoint_save(checkpoint, sums, counts, categories, completed, skipped)
                finally:
                    bdf_path.unlink(missing_ok=True)
        valid_images = counts > 0
        missing = int(np.sum(~valid_images))
        if not np.any(valid_images):
            raise RuntimeError(f"{subject=}: no training images have valid EEG epochs.")
        if np.any(categories[valid_images] == ""):
            raise RuntimeError(f"{subject=}: observed images are missing category labels for leak-resistant CV.")
        y = np.full((N_IMAGES, sums.shape[1]), np.nan, dtype=np.float32)
        y[valid_images] = sums[valid_images] / counts[valid_images, None]
        report, prediction, baseline = _train_subject(
            subject, x[valid_images], y[valid_images], categories[valid_images], result_dir / "models"
        )
        report["n_images_missing_eeg"] = missing
        report["trials_averaged"] = int(counts.sum())
        report["repetitions_per_image_min"] = int(counts[valid_images].min())
        report["repetitions_per_image_max"] = int(counts[valid_images].max())
        report["available_runs"] = len(completed)
        report["skipped_runs"] = sorted(skipped)
        all_reports.append(report)
        full_prediction = np.full_like(y, np.nan)
        full_baseline = np.full_like(y, np.nan)
        full_prediction[valid_images] = prediction
        full_baseline[valid_images] = baseline
        all_predictions[f"sub_{subject:02d}_pred"] = full_prediction
        all_targets[f"sub_{subject:02d}_actual"] = y
        all_baselines[f"sub_{subject:02d}_baseline"] = full_baseline
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)

    summary = {
        "dataset": "THINGS-EEG2 v1.1.1",
        "training_partition": "all 16,540 official training images; test partition untouched",
        "subjects": N_SUBJECTS, "trials_averaged_total": int(sum(r["trials_averaged"] for r in all_reports)),
        "model": "participant-specific linear ridge regression from projected FlyVis activity to EEG features",
        "flyvis_projection_dimensions": projection_dims,
        "flyvis_settings": {"pretrained_model": "flow/0000/000", "frames": frames, "dt": dt,
                            "projection": "seeded Gaussian random projection", "seed": RANDOM_SEED},
        "eeg_feature": f"63 EEG channel means over {EEG_TMIN:.2f}-{EEG_TMAX:.2f}s post stimulus; 4 repeats averaged per image and participant",
        "validation": "5-fold category-grouped CV on training images; official 200-image test split untouched",
        "subjects_report": all_reports,
    }
    result_dir.mkdir(parents=True, exist_ok=True)
    (result_dir / "full_training_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    np.savez_compressed(result_dir / "full_training_predictions.npz", image_ids=np.asarray(ids),
                        **all_predictions, **all_targets, **all_baselines)
    _save_full_training_figure(all_reports, result_dir / "full_training_metrics.png")
    return summary


def _save_full_training_figure(reports: list[dict], output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    subjects = [r["subject"] for r in reports]
    model_mse = [r["cross_validated"]["mean_squared_error"] for r in reports]
    baseline_mse = [r["mean_baseline"]["mean_squared_error"] for r in reports]
    model_r = [r["cross_validated"]["mean_channel_pearson_r"] for r in reports]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    idx = np.arange(len(subjects))
    width = 0.38
    axes[0].bar(idx - width / 2, model_mse, width, label="FlyVis ridge")
    axes[0].bar(idx + width / 2, baseline_mse, width, label="train mean baseline")
    axes[0].set_xticks(idx, subjects, rotation=45)
    axes[0].set_ylabel("Category-held-out MSE")
    axes[0].set_title("EEG prediction error by participant")
    axes[0].legend()
    axes[1].bar(idx, model_r, color="#6c5ce7")
    axes[1].axhline(0, color="black", linewidth=.8)
    axes[1].set_xticks(idx, subjects, rotation=45)
    axes[1].set_ylabel("Mean channel Pearson r")
    axes[1].set_title("FlyVis prediction correlation by participant")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)
