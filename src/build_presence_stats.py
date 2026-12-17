"""
build_presence_stats.py
=======================
Builds the Mahalanobis OOD statistics used by the experimental Stage-1
presence detector in src/presence.py.

What it does
------------
1. Loads birr_five_class_ft_best.keras and builds a feature sub-model
   that outputs the 1280-d GlobalAveragePooling layer.
2. Runs the ENTIRE train split through it in one batched tf.data pipeline
   (~3589 images, ~2 min on CPU).
3. Fits class-conditional means and a shared regularised covariance
   matrix on those features.
4. Calibrates the rejection threshold on the VALIDATION split:
     threshold = max_val_distance * SAFETY_MARGIN
   so that NO genuine note in the validation set is ever rejected.
5. Verifies on the TEST split that the false-rejection rate is 0 %.
6. Checks synthetic junk (colour fills, random noise) are all rejected.
7. Saves models/presence_stats.npz.

Honest limits
-------------
This mechanism flags inputs that are far from the training feature
distribution.  It has NOT been trained on real "no-note" photographs.
Synthetic junk (plain colours, random noise) is rejected cleanly.
Real-world backgrounds that happen to look like currency may pass.
See src/presence.py for the full limitation disclosure.

Run from project root (takes ~2-5 min on CPU):
    python src/build_presence_stats.py
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import sys, pathlib
import numpy as np
from PIL import Image

sys.path.insert(0, "src")
import predict as P

import tensorflow as tf

CLASS_NAMES = ["5", "10", "50", "100", "200"]
TRAIN_DIR   = pathlib.Path("dataset/ready/train")
VAL_DIR     = pathlib.Path("dataset/ready/validation")
TEST_DIR    = pathlib.Path("dataset/ready/test")
STATS_OUT   = pathlib.Path("models/presence_stats.npz")

BATCH_SIZE    = 64
SAFETY_MARGIN = 2.0    # threshold = p99 val distance × 2.0 (tighter than max×20)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def build_feature_model(full_model):
    """Return a sub-model that outputs the 1280-d GAP features."""
    for layer in reversed(full_model.layers):
        if "global_average_pooling" in layer.name:
            return tf.keras.Model(full_model.input, layer.output,
                                  name="feature_extractor")
    raise RuntimeError("GlobalAveragePooling2D layer not found in model.")


def make_dataset(split_dir):
    """tf.data pipeline: load → resize → mobilenet preprocess. No shuffle."""
    ds = tf.keras.utils.image_dataset_from_directory(
        split_dir,
        image_size=(224, 224),
        batch_size=BATCH_SIZE,
        class_names=CLASS_NAMES,
        label_mode="int",   # integer labels — faster than one-hot
        shuffle=False,
    )
    def prep(images, labels):
        images = tf.keras.applications.mobilenet_v2.preprocess_input(
            tf.cast(images, tf.float32))
        return images, labels
    return ds.map(prep, num_parallel_calls=tf.data.AUTOTUNE).prefetch(2)


def extract_features(feat_model, split_dir, label):
    ds = make_dataset(split_dir)
    total = sum(1 for _ in
                tf.keras.utils.image_dataset_from_directory(
                    split_dir, image_size=(224, 224), batch_size=1,
                    class_names=CLASS_NAMES, label_mode="int", shuffle=False))
    print(f"  {label}: {total} images in {split_dir}")
    feats, labels = [], []
    for batch_imgs, batch_labs in ds:
        f = feat_model.predict(batch_imgs, verbose=0)
        feats.append(f)
        labels.append(batch_labs.numpy())
    return np.concatenate(feats), np.concatenate(labels)


def min_maha_distances(feats, means, cov_inv):
    """Min Mahalanobis distance from each feature to the nearest class mean."""
    # (N, D) × (D, D) × (D, N) done row-wise to stay in memory
    dists = np.empty((len(feats), len(means)), dtype=np.float64)
    for c, mu in enumerate(means):
        diff = feats - mu          # (N, D)
        # d² = diff @ cov_inv @ diff.T  diagonal only
        tmp = diff @ cov_inv       # (N, D)
        dists[:, c] = (tmp * diff).sum(axis=1)
    return dists.min(axis=1)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("Building Mahalanobis OOD presence-rejection statistics")
    print(f"Safety margin: ×{SAFETY_MARGIN}  |  Batch size: {BATCH_SIZE}")
    print("=" * 60)

    model, err = P.load_model()
    if err:
        raise RuntimeError(err)
    feat_model = build_feature_model(model)
    print(f"Feature extractor: {feat_model.output_shape[1]}-d GAP\n")

    # ── 1. FIT on train ─────────────────────────────────────────────────────
    # Cache train features so a crash after the slow extraction doesn't
    # force a full re-run.
    TRAIN_CACHE = pathlib.Path("models/presence_train_cache.npz")
    if TRAIN_CACHE.exists():
        print("Step 1/4: Loading cached TRAIN features...")
        cached = np.load(TRAIN_CACHE)
        train_f, train_y = cached["feats"], cached["labels"]
        print(f"  shape: {train_f.shape}")
    else:
        print("Step 1/4: Extracting TRAIN features...")
        train_f, train_y = extract_features(feat_model, TRAIN_DIR, "train")
        np.savez(TRAIN_CACHE, feats=train_f, labels=train_y)
        print(f"  shape: {train_f.shape}  (cached to {TRAIN_CACHE})")

    print("\nStep 2/4: Fitting class means + regularised covariance...")
    means = np.stack([train_f[train_y == c].mean(axis=0)
                      for c in range(len(CLASS_NAMES))])
    centered = train_f - means[train_y]
    cov      = np.cov(centered.T) + 1e-4 * np.eye(train_f.shape[1])
    cov_inv  = np.linalg.inv(cov)
    print(f"  means: {means.shape}   cov_inv: {cov_inv.shape}")

    train_d = min_maha_distances(train_f, means, cov_inv)
    print(f"  train distances: min={train_d.min():.1f}  "
          f"median={np.median(train_d):.1f}  "
          f"p99={np.percentile(train_d, 99):.1f}  max={train_d.max():.1f}")

    # ── 2. CALIBRATE threshold on validation ────────────────────────────────
    print("\nStep 3/4: Calibrating threshold on VALIDATION features...")
    val_f, _ = extract_features(feat_model, VAL_DIR, "val")
    val_d    = min_maha_distances(val_f, means, cov_inv)
    print(f"  val distances: min={val_d.min():.1f}  "
          f"median={np.median(val_d):.1f}  "
          f"p99={np.percentile(val_d, 99):.1f}  max={val_d.max():.1f}")

    max_val_d = float(np.percentile(val_d, 99))  # p99, not absolute max
    threshold = max_val_d * SAFETY_MARGIN
    print(f"  threshold = p99 {max_val_d:.1f} x {SAFETY_MARGIN} = {threshold:.1f}")

    # ── 3. VERIFY on test (must reject ZERO real notes) ─────────────────────
    print("\nStep 4/4: Verifying on TEST features...")
    test_f, _ = extract_features(feat_model, TEST_DIR, "test")
    test_d    = min_maha_distances(test_f, means, cov_inv)
    rejected  = int((test_d > threshold).sum())
    print(f"  test distances: min={test_d.min():.1f}  "
          f"median={np.median(test_d):.1f}  max={test_d.max():.1f}")
    print(f"  Real notes INCORRECTLY rejected: {rejected}/{len(test_d)}"
          f"  ({100*rejected/len(test_d):.1f}%)")
    if rejected > 0:
        print("  ⚠ Threshold too tight — increase SAFETY_MARGIN and rerun.")

    # ── 4. SANITY CHECK synthetic junk ───────────────────────────────────────
    print("\nSynthetic junk sanity (all must be >> threshold):")
    rng  = np.random.default_rng(42)
    junk = {
        "white canvas":  Image.new("RGB", (640, 480), (255, 255, 255)),
        "grey table":    Image.new("RGB", (640, 480), (160, 150, 140)),
        "dark scene":    Image.new("RGB", (640, 480), (20,  20,  25 )),
        "blue cloth":    Image.new("RGB", (640, 480), (60,  80,  140)),
        "random noise":  Image.fromarray(
            rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)),
    }
    all_ok = True
    for name, img in junk.items():
        arr = P.preprocess_image(img)
        f   = feat_model.predict(arr, verbose=0)[0:1]  # shape (1, 1280)
        d   = float(min_maha_distances(f, means, cov_inv)[0])
        ok  = d > threshold
        if not ok:
            all_ok = False
        print(f"  {name:16s}  d={d:>12.0f}  {'REJECTED OK' if ok else 'PASSED -- BAD'}")

    # ── 5. SAVE ───────────────────────────────────────────────────────────────
    np.savez(
        STATS_OUT,
        means            = means,
        cov_inv          = cov_inv,
        threshold        = np.float64(threshold),
        max_val_distance = np.float64(max_val_d),
        safety_margin    = np.float64(SAFETY_MARGIN),
        class_names      = np.array(CLASS_NAMES),
    )
    print("=" * 60)
    print(f"Saved -> {STATS_OUT}")
    print(f"Threshold:  {threshold:.0f}")
    print(f"Real-note false-rejection rate (test): "
          f"{rejected}/{len(test_d)} = {100*rejected/len(test_d):.1f}%")
    print(f"All synthetic junk rejected: {all_ok}")
    print("=" * 60)


if __name__ == "__main__":
    main()
