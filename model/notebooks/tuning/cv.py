"""5-fold group cross-validation over train + val (the test set is never read here).

Every photo in train + val is predicted exactly once by a model that never saw it (or any of its
near-duplicates: folds respect the `group` column of dataset/splits/manifest.csv). That scores a
setting on 844 photos instead of 142, so differences between settings are far less noisy.

Usage inside the trainer container:
    python cv.py train <mobilenet|effnet> <name> <fold 0-4> key=value ...
    python cv.py score
"""

import glob
import os
import sys
import time

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_GPU_ALLOCATOR"] = "cuda_malloc_async"
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = "/workspace/dataset/splits"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "oof")
K = 5


def pool():
    # Train + val photos with labels and duplicate groups, in a fixed order.
    m = pd.read_csv(f"{ROOT}/manifest.csv")
    m = m[m["split"].isin(["train", "val"])].reset_index(drop=True)
    m["file"] = [f"{ROOT}/{s}/{l}/{os.path.basename(p)}" for s, l, p in zip(m["split"], m["label"], m["clean_path"])]
    classes = sorted(m["label"].unique())
    m["y"] = m["label"].map({c: i for i, c in enumerate(classes)})
    folds = np.zeros(len(m), int)
    for k, (_, idx) in enumerate(StratifiedGroupKFold(K, shuffle=True, random_state=42).split(m, m["y"], m["group"])):
        folds[idx] = k
    m["fold"] = folds
    return m, classes


def score():
    from itertools import combinations
    from sklearn.metrics import f1_score
    m, _ = pool()
    y = m["y"].to_numpy()
    runs = {}
    for name in sorted({os.path.basename(p).rsplit("_f", 1)[0] for p in glob.glob(f"{OUT}/*_f*.npz")}):
        parts = [np.load(f"{OUT}/{name}_f{k}.npz") for k in range(K) if os.path.exists(f"{OUT}/{name}_f{k}.npz")]
        if len(parts) < K:
            print(f"{name}: only {len(parts)}/{K} folds done")
            continue
        p = np.zeros((len(m), parts[0]["p"].shape[1]))
        pf = np.zeros_like(p)
        for r in parts:
            p[r["idx"]], pf[r["idx"]] = r["p"], r["pf"]
        runs[name] = (p, pf)

    def report(label, p):
        pred = p.argmax(1)
        top3 = np.mean([y[i] in np.argsort(p[i])[-3:] for i in range(len(y))])
        print(f"{label:55s} acc={np.mean(pred == y):.3f} f1={f1_score(y, pred, average='macro'):.3f} top3={top3:.3f}")

    for name, (p, pf) in runs.items():
        report(name, p)
        report(name + " +flipTTA", (p + pf) / 2)
    for k in range(2, min(len(runs), 4) + 1):
        for combo in combinations(runs, k):
            report(" + ".join(combo), np.mean([runs[n][0] for n in combo], 0))


def train(model_name, name, fold, args):
    import tensorflow as tf
    import keras
    from keras import layers

    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    cfg = dict(size=224, mixup=0.0, lr2=1e-4, ep1=15, ep2=40, wd=1e-4, drop=0.3, ls=0.1, bs=32,
               seed=42, alpha=1.4, freeze_bn=1, aug="std", ema=0, gradual=0, cutmix=0.0)
    for kv in args:
        k, v = kv.split("=")
        cfg[k] = type(cfg[k])(v)
    keras.utils.set_random_seed(cfg["seed"] + fold)
    size = (cfg["size"], cfg["size"])
    m, classes = pool()
    n = len(classes)

    def images(rows):
        # Same decoding as image_dataset_from_directory: RGB, bilinear resize, float32 in [0, 255].
        def read(path, label):
            img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
            img = tf.image.resize(img, size, method="bilinear")
            return img, tf.one_hot(label, n)
        ds = tf.data.Dataset.from_tensor_slices((rows["file"].to_numpy(), rows["y"].to_numpy()))
        return ds.map(read, num_parallel_calls=tf.data.AUTOTUNE).cache()

    tr, ho = m[m["fold"] != fold], m[m["fold"] == fold]
    train_raw, hold_raw = images(tr), images(ho)
    for _ in train_raw.batch(256):  # fill the cache completely before any shuffling
        pass
    counts = np.bincount(tr["y"], minlength=n)
    cw = tf.constant(len(tr) / (n * counts), tf.float32)

    def mixup(x, y):
        a = cfg["mixup"]
        b = tf.shape(x)[0]
        g1, g2 = tf.random.gamma([b], a), tf.random.gamma([b], a)
        lam = g1 / (g1 + g2)
        idx = tf.random.shuffle(tf.range(b))
        lx, ly = tf.reshape(lam, [-1, 1, 1, 1]), tf.reshape(lam, [-1, 1])
        return x * lx + tf.gather(x, idx) * (1 - lx), y * ly + tf.gather(y, idx) * (1 - ly)

    def cutmix(x, y):
        # Paste a random box from another photo of the batch; labels mix by the pasted area.
        b = tf.shape(x)[0]
        h, w = size
        lam = tf.random.uniform([])
        ch = tf.cast(h * tf.sqrt(1 - lam), tf.int32)
        cw_ = tf.cast(w * tf.sqrt(1 - lam), tf.int32)
        cy = tf.random.uniform([], 0, h, tf.int32)
        cx = tf.random.uniform([], 0, w, tf.int32)
        y0, y1 = tf.clip_by_value(cy - ch // 2, 0, h), tf.clip_by_value(cy + ch // 2, 0, h)
        x0, x1 = tf.clip_by_value(cx - cw_ // 2, 0, w), tf.clip_by_value(cx + cw_ // 2, 0, w)
        rows = tf.logical_and(tf.range(h) >= y0, tf.range(h) < y1)
        cols = tf.logical_and(tf.range(w) >= x0, tf.range(w) < x1)
        mask = tf.cast(tf.logical_and(rows[:, None], cols[None, :]), tf.float32)[None, :, :, None]
        idx = tf.random.shuffle(tf.range(b))
        area = tf.reduce_mean(mask)
        apply = tf.random.uniform([]) < cfg["cutmix"]
        mask, area = tf.cond(apply, lambda: (mask, area), lambda: (tf.zeros_like(mask), 0.0))
        return x * (1 - mask) + tf.gather(x, idx) * mask, y * (1 - area) + tf.gather(y, idx) * area

    ds = train_raw.shuffle(2048, reshuffle_each_iteration=True).batch(cfg["bs"])
    if cfg["mixup"] > 0:
        ds = ds.map(mixup, num_parallel_calls=tf.data.AUTOTUNE)
    if cfg["cutmix"] > 0:
        ds = ds.map(cutmix, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.map(lambda x, y: (x, y, tf.reduce_sum(y * cw, axis=1))).prefetch(tf.data.AUTOTUNE)
    steps = int(np.ceil(len(tr) / cfg["bs"]))

    if cfg["aug"] == "strong":
        aug = keras.Sequential([layers.RandomFlip("horizontal_and_vertical"), layers.RandomRotation(0.15),
                                layers.RandomZoom((-0.3, 0.1)), layers.RandomTranslation(0.15, 0.15),
                                layers.RandomContrast(0.3), layers.RandomBrightness(0.2, value_range=(0, 255))])
    else:
        aug = keras.Sequential([layers.RandomFlip("horizontal"), layers.RandomRotation(0.08), layers.RandomZoom(0.15),
                                layers.RandomTranslation(0.1, 0.1), layers.RandomContrast(0.2),
                                layers.RandomBrightness(0.15, value_range=(0, 255))])
    inputs = keras.Input(size + (3,))
    x = aug(inputs)
    if model_name == "mobilenet":
        base = keras.applications.MobileNetV2(input_shape=size + (3,), alpha=cfg["alpha"], include_top=False,
                                              weights="imagenet")
        x = layers.Rescaling(1 / 127.5, offset=-1)(x)
    else:
        base = keras.applications.EfficientNetB0(input_shape=size + (3,), include_top=False, weights="imagenet")
    base.trainable = False
    x = base(x, training=False)
    x = layers.Dropout(cfg["drop"])(layers.GlobalAveragePooling2D()(x))
    model = keras.Model(inputs, layers.Dense(n, activation="softmax")(x))
    loss = keras.losses.CategoricalCrossentropy(label_smoothing=cfg["ls"])

    start = time.time()
    model.compile(keras.optimizers.Adam(1e-3), loss)
    model.fit(ds, epochs=cfg["ep1"], verbose=0)
    def unfreeze(top_fraction):
        # Unfreeze the top `top_fraction` of the base's layers (1.0 = all), BatchNorm per freeze_bn.
        cut = int(len(base.layers) * (1 - top_fraction))
        base.trainable = True
        for i, layer in enumerate(base.layers):
            layer.trainable = i >= cut and not (cfg["freeze_bn"] and isinstance(layer, layers.BatchNormalization))

    ep2 = cfg["ep2"]
    if cfg["gradual"]:  # gradual unfreezing: top third of the base first, then the whole base
        warm = ep2 // 4
        unfreeze(1 / 3)
        model.compile(keras.optimizers.AdamW(cfg["lr2"], weight_decay=cfg["wd"]), loss)
        model.fit(ds, epochs=warm, verbose=0)
        ep2 -= warm
    unfreeze(1.0)
    model.compile(keras.optimizers.AdamW(keras.optimizers.schedules.CosineDecay(cfg["lr2"], ep2 * steps),
                                         weight_decay=cfg["wd"], use_ema=bool(cfg["ema"])), loss)
    model.fit(ds, epochs=ep2, verbose=0)

    xs = hold_raw.map(lambda a, b: a).batch(64)
    p = model.predict(xs, verbose=0)
    pf = model.predict(xs.map(tf.image.flip_left_right), verbose=0)
    y = ho["y"].to_numpy()
    os.makedirs(OUT, exist_ok=True)
    np.savez(f"{OUT}/{name}_f{fold}.npz", idx=ho.index.to_numpy(), p=p, pf=pf)
    print(f"RESULT {name:14s} fold={fold} acc={np.mean(p.argmax(1) == y):.3f} "
          f"acc_tta={np.mean((p + pf).argmax(1) == y):.3f} n={len(y)} min={(time.time() - start) / 60:.1f}",
          flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "score":
        score()
    else:
        train(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5:])
