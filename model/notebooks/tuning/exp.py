"""Hyper-parameter experiments (validation set only; the test set is never read here).

Usage inside the trainer container:  python exp.py <model> <name> key=value ...
Prints one RESULT line with the best validation accuracy / macro-F1.
"""

import os
import sys
import time

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import tensorflow as tf
import keras
from keras import layers
from sklearn.metrics import f1_score

for g in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(g, True)

MODEL, NAME = sys.argv[1], sys.argv[2]
cfg = dict(size=224, mixup=0.0, unfreeze="all", lr1=1e-3, lr2=1e-4, ep1=15, ep2=40, wd=1e-4,
           drop=0.3, ls=0.1, aug="std", bs=32, freeze_bn=1, seed=42, cw=1, width=32, ep=300,
           alpha=1.0, ema=0)
for kv in sys.argv[3:]:
    k, v = kv.split("=")
    cfg[k] = type(cfg[k])(v) if not isinstance(cfg[k], str) else v
keras.utils.set_random_seed(cfg["seed"])
SIZE = (cfg["size"], cfg["size"])
SPLIT = "/workspace/dataset/splits"
CLASSES = sorted(os.listdir(f"{SPLIT}/train"))
N = len(CLASSES)


def load(name):
    return keras.utils.image_dataset_from_directory(
        f"{SPLIT}/{name}", label_mode="categorical", class_names=CLASSES, image_size=SIZE,
        batch_size=None, shuffle=False, verbose=False)


train_raw, val_raw = load("train"), load("val")
y_tr = np.concatenate([y.numpy().argmax(1) for _, y in train_raw.batch(512)])
cw = len(y_tr) / (N * np.bincount(y_tr, minlength=N))
CW = tf.constant(cw, tf.float32)


def mixup(x, y):
    # Blend each image/label with another random one from the batch.
    a = cfg["mixup"]
    b = tf.shape(x)[0]
    g1 = tf.random.gamma([b], a)
    g2 = tf.random.gamma([b], a)
    lam = g1 / (g1 + g2)
    idx = tf.random.shuffle(tf.range(b))
    lx = tf.reshape(lam, [-1, 1, 1, 1])
    ly = tf.reshape(lam, [-1, 1])
    return x * lx + tf.gather(x, idx) * (1 - lx), y * ly + tf.gather(y, idx) * (1 - ly)


def add_weights(x, y):
    return x, y, tf.reduce_sum(y * CW, axis=1)  # class weight from (soft) label


train_ds = train_raw.cache().shuffle(2048, reshuffle_each_iteration=True).batch(cfg["bs"])
if cfg["mixup"] > 0:
    train_ds = train_ds.map(mixup, num_parallel_calls=tf.data.AUTOTUNE)
if cfg["cw"]:
    train_ds = train_ds.map(add_weights)
train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
val_ds = val_raw.cache().batch(64).prefetch(tf.data.AUTOTUNE)
y_val = np.concatenate([y.numpy().argmax(1) for _, y in val_raw.batch(512)])


def augmentation():
    if cfg["aug"] == "light":
        return keras.Sequential([layers.RandomFlip("horizontal"), layers.RandomRotation(0.05),
                                 layers.RandomZoom(0.1)])
    if cfg["aug"] == "strong":
        return keras.Sequential([layers.RandomFlip("horizontal_and_vertical"), layers.RandomRotation(0.15),
                                 layers.RandomZoom((-0.3, 0.1)), layers.RandomTranslation(0.15, 0.15),
                                 layers.RandomContrast(0.3), layers.RandomBrightness(0.2, value_range=(0, 255))])
    return keras.Sequential([layers.RandomFlip("horizontal"), layers.RandomRotation(0.08), layers.RandomZoom(0.15),
                             layers.RandomTranslation(0.1, 0.1), layers.RandomContrast(0.2),
                             layers.RandomBrightness(0.15, value_range=(0, 255))])


class ValF1(keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.best = (0, 0, 0)
        self.best_w = None

    def on_epoch_end(self, epoch, logs=None):
        p = self.model.predict(val_ds, verbose=0).argmax(1)
        acc = float((p == y_val).mean())
        f1 = f1_score(y_val, p, average="macro")
        if acc + f1 > sum(self.best[:2]):
            self.best = (acc, f1, epoch + 1)


def loss():
    return keras.losses.CategoricalCrossentropy(label_smoothing=cfg["ls"])


def cosine(lr, epochs, warm=0):
    steps = epochs * int(train_ds.cardinality())
    if warm:
        return keras.optimizers.schedules.CosineDecay(lr / 20, steps, warmup_target=lr,
                                                      warmup_steps=warm * int(train_ds.cardinality()))
    return keras.optimizers.schedules.CosineDecay(lr, steps)


tracker = ValF1()
start = time.time()
inputs = keras.Input(SIZE + (3,))
x = augmentation()(inputs)

if MODEL == "cnn":
    def block(x, f, s=1):
        sc = x
        y = layers.Conv2D(f, 3, strides=s, padding="same", use_bias=False)(x)
        y = layers.Activation("relu")(layers.BatchNormalization()(y))
        y = layers.BatchNormalization()(layers.Conv2D(f, 3, padding="same", use_bias=False)(y))
        if s != 1 or sc.shape[-1] != f:
            sc = layers.BatchNormalization()(layers.Conv2D(f, 1, strides=s, use_bias=False)(sc))
        return layers.Activation("relu")(layers.Add()([y, sc]))
    w = cfg["width"]
    x = layers.Rescaling(1 / 255)(x)
    x = layers.Activation("relu")(layers.BatchNormalization()(layers.Conv2D(w, 5, strides=2, padding="same", use_bias=False)(x)))
    x = layers.MaxPooling2D(3, 2, padding="same")(x)
    for f, s in [(w, 1), (2 * w, 2), (4 * w, 2), (8 * w, 2)]:
        x = block(x, f, s)
        x = block(x, f)
    x = layers.Dropout(cfg["drop"])(layers.GlobalAveragePooling2D()(x))
    model = keras.Model(inputs, layers.Dense(N, activation="softmax")(x))
    model.compile(keras.optimizers.AdamW(cosine(cfg["lr1"], cfg["ep"], warm=5), weight_decay=cfg["wd"], use_ema=bool(cfg["ema"])),
                  loss(), metrics=["accuracy"])
    model.fit(train_ds, validation_data=val_ds, epochs=cfg["ep"], callbacks=[tracker], verbose=0)
    tracker.on_epoch_end(cfg["ep"])  # after fit: EMA weights (if enabled) are now in the model
else:
    if MODEL == "mobilenet":
        base = keras.applications.MobileNetV2(input_shape=SIZE + (3,), alpha=cfg["alpha"], include_top=False,
                                              weights="imagenet")
        x = layers.Rescaling(1 / 127.5, offset=-1)(x)
    else:
        base = keras.applications.EfficientNetB0(input_shape=SIZE + (3,), include_top=False, weights="imagenet")
    base.trainable = False
    x = base(x, training=False)
    x = layers.Dropout(cfg["drop"])(layers.GlobalAveragePooling2D()(x))
    model = keras.Model(inputs, layers.Dense(N, activation="softmax")(x))
    model.compile(keras.optimizers.Adam(cfg["lr1"]), loss(), metrics=["accuracy"])
    model.fit(train_ds, validation_data=val_ds, epochs=cfg["ep1"], callbacks=[tracker], verbose=0)
    base.trainable = True
    if cfg["unfreeze"] != "all":
        for layer in base.layers[:-int(cfg["unfreeze"])]:
            layer.trainable = False
    if cfg["freeze_bn"]:
        for layer in base.layers:
            if isinstance(layer, layers.BatchNormalization):
                layer.trainable = False
    model.compile(keras.optimizers.AdamW(cosine(cfg["lr2"], cfg["ep2"]), weight_decay=cfg["wd"], use_ema=bool(cfg["ema"])),
                  loss(), metrics=["accuracy"])
    model.fit(train_ds, validation_data=val_ds, epochs=cfg["ep2"], callbacks=[tracker], verbose=0)
    tracker.on_epoch_end(cfg["ep1"] + cfg["ep2"])  # after fit: EMA weights (if enabled) are now in the model

acc, f1, ep = tracker.best
print(f"RESULT {MODEL:9s} {NAME:28s} val_acc={acc:.3f} val_f1={f1:.3f} best_epoch={ep} "
      f"min={(time.time() - start) / 60:.1f} cfg={ {k: v for k, v in cfg.items()} }", flush=True)
