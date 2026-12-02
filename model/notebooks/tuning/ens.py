"""Ensemble / test-time-augmentation experiments (validation set only; the test set is never read here).

Trains one transfer model for a FIXED number of epochs (no best-epoch picking, so the validation
score is an honest estimate) and saves its validation probabilities, with and without a horizontal
flip, to probs/<name>.npz so ensembles can be scored afterwards with `python ens.py score`.

Usage inside the trainer container:
    python ens.py train <mobilenet|effnet> <name> key=value ...
    python ens.py score
"""

import glob
import os
import sys
import time

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np

SPLIT = "/workspace/dataset/splits"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "probs")
CLASSES = sorted(os.listdir(f"{SPLIT}/train"))
N = len(CLASSES)


def score():
    from itertools import combinations
    from sklearn.metrics import f1_score
    runs = {os.path.basename(p)[:-4]: np.load(p) for p in sorted(glob.glob(f"{OUT}/*.npz"))}
    y = next(iter(runs.values()))["y"]

    def report(label, p):
        pred = p.argmax(1)
        top3 = np.mean([y[i] in np.argsort(p[i])[-3:] for i in range(len(y))])
        print(f"{label:60s} acc={np.mean(pred == y):.3f} f1={f1_score(y, pred, average='macro'):.3f} top3={top3:.3f}")

    for name, r in runs.items():
        report(name, r["p"])
        report(name + " +flipTTA", (r["p"] + r["pf"]) / 2)
    names = list(runs)
    for k in range(2, len(names) + 1):
        for combo in combinations(names, k):
            if k > 3 and len(combo) != len(names):
                continue
            report(" + ".join(combo) + " +TTA", np.mean([(runs[n]["p"] + runs[n]["pf"]) / 2 for n in combo], 0))


def train(model_name, name, args):
    import tensorflow as tf
    import keras
    from keras import layers

    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    cfg = dict(size=224, mixup=0.0, lr2=1e-4, ep1=15, ep2=40, wd=1e-4, drop=0.3, ls=0.1, bs=32,
               seed=42, alpha=1.4)
    for kv in args:
        k, v = kv.split("=")
        cfg[k] = type(cfg[k])(v)
    keras.utils.set_random_seed(cfg["seed"])
    size = (cfg["size"], cfg["size"])

    def load(split):
        return keras.utils.image_dataset_from_directory(
            f"{SPLIT}/{split}", label_mode="categorical", class_names=CLASSES, image_size=size,
            batch_size=None, shuffle=False, verbose=False)

    train_raw, val_raw = load("train").cache(), load("val").cache()
    y_tr = np.concatenate([y.numpy().argmax(1) for _, y in train_raw.batch(512)])  # fills the cache fully
    cw = tf.constant(len(y_tr) / (N * np.bincount(y_tr, minlength=N)), tf.float32)

    def mixup(x, y):
        a = cfg["mixup"]
        b = tf.shape(x)[0]
        g1, g2 = tf.random.gamma([b], a), tf.random.gamma([b], a)
        lam = g1 / (g1 + g2)
        idx = tf.random.shuffle(tf.range(b))
        lx, ly = tf.reshape(lam, [-1, 1, 1, 1]), tf.reshape(lam, [-1, 1])
        return x * lx + tf.gather(x, idx) * (1 - lx), y * ly + tf.gather(y, idx) * (1 - ly)

    ds = train_raw.shuffle(2048, reshuffle_each_iteration=True).batch(cfg["bs"])
    if cfg["mixup"] > 0:
        ds = ds.map(mixup, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.map(lambda x, y: (x, y, tf.reduce_sum(y * cw, axis=1))).prefetch(tf.data.AUTOTUNE)
    steps = int(ds.cardinality())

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
    model = keras.Model(inputs, layers.Dense(N, activation="softmax")(x))
    loss = keras.losses.CategoricalCrossentropy(label_smoothing=cfg["ls"])

    start = time.time()
    model.compile(keras.optimizers.Adam(1e-3), loss, metrics=["accuracy"])
    model.fit(ds, epochs=cfg["ep1"], verbose=0)
    base.trainable = True
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
    model.compile(keras.optimizers.AdamW(keras.optimizers.schedules.CosineDecay(cfg["lr2"], cfg["ep2"] * steps),
                                         weight_decay=cfg["wd"]), loss, metrics=["accuracy"])
    model.fit(ds, epochs=cfg["ep2"], verbose=0)

    xs = val_raw.batch(64)
    y = np.concatenate([b.numpy().argmax(1) for _, b in xs])
    p = model.predict(xs.map(lambda a, b: a), verbose=0)
    pf = model.predict(xs.map(lambda a, b: tf.image.flip_left_right(a)), verbose=0)
    os.makedirs(OUT, exist_ok=True)
    np.savez(f"{OUT}/{name}.npz", y=y, p=p, pf=pf)
    print(f"RESULT {name:20s} val_acc={np.mean(p.argmax(1) == y):.3f} "
          f"val_acc_tta={np.mean((p + pf).argmax(1) == y):.3f} min={(time.time() - start) / 60:.1f} cfg={cfg}",
          flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "score":
        score()
    else:
        train(sys.argv[2], sys.argv[3], sys.argv[4:])
