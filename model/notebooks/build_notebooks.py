"""Generates the two project notebooks:

    01_data_preprocessing.ipynb   raw photos -> cleaned, de-duplicated, split dataset
    02_model_training.ipynb       split dataset -> three trained, evaluated, compared models

The notebooks are the deliverable; this script only exists so their cells can be reviewed and
regenerated as plain Python. Run:  python build_notebooks.py
"""

from pathlib import Path

import nbformat as nbf

NOTEBOOKS: dict[str, list] = {"01_data_preprocessing": [], "02_model_training": []}
current = NOTEBOOKS["01_data_preprocessing"]


def notebook(name: str) -> None:
    global current
    current = NOTEBOOKS[name]


def md(text: str) -> None:
    current.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text: str) -> None:
    current.append(nbf.v4.new_code_cell(text.strip("\n")))


# #############################################################################
#  NOTEBOOK 1: DATA PREPROCESSING
# #############################################################################
notebook("01_data_preprocessing")

md(r"""
# Bhutanese Food Recognition, Part 1: Data Preprocessing

This notebook turns the raw photos in `dataset/Bhutanese_Food_Data/` into a clean dataset that is
ready for training, and splits it into training, validation and test sets.
Model training happens in the next notebook, `02_model_training.ipynb`.

**Steps**

1. Setup: imports, configuration
2. Exploratory data analysis (EDA): class balance, file formats, image sizes
3. Data cleaning: unreadable files, colour modes, EXIF rotation, tiny images, duplicates
4. Train / validation / test split (stratified, and duplicate-aware so no photo leaks into test)

**Output** (read by notebook 2)

* `dataset/processed/<class>/`: cleaned RGB JPEGs
* `dataset/splits/{train,val,test}/<class>/`: the three splits
* `dataset/splits/manifest.csv`: which original file went to which split
* `dataset/splits/dataset_info.json`: class names and split sizes
""")

md(r"""
## 1. Setup

### 1.1 Imports
""")

code(r"""
# Standard library
import json
import random
import shutil
from pathlib import Path

# Data handling and plotting
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display

# Image reading and duplicate detection
from PIL import Image, ImageOps
import imagehash
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

# Group-aware, stratified splitting
from sklearn.model_selection import StratifiedGroupKFold
""")

md(r"""
### 1.2 Configuration

Every number we might want to change lives in this one cell.
""")

code(r"""
SEED = 42                 # makes the split repeatable

# Cleaning thresholds
MAX_SIDE = 512            # cleaned copies are shrunk so their longest side is at most 512 px (training uses 224, so no useful detail is lost)
MIN_SIDE = 100            # images whose shorter side is below this are too small to be useful and are dropped
DUP_HAMMING = 6           # perceptual-hash distance <= 6: the "same photo" (re-saved, resized, re-encoded or lightly cropped) -> keep one copy
GROUP_HAMMING = 12        # distance <= 12: very similar photos (e.g. frames of the same scene) -> they must all land in the same split
# (Both thresholds were chosen by looking at image pairs at each distance: <= 6 were always the same
#  photo, 10-12 were a mix of the same scene and merely similar-looking dishes, 14+ were unrelated.)

# Split sizes (the rest, about 70%, is training data)
TEST_FRACTION = 0.15
VAL_FRACTION = 0.15

# Folder locations. The project root is found by walking up from wherever the notebook runs.
PROJECT_ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents]
                    if (p / "dataset" / "Bhutanese_Food_Data").is_dir())
RAW_DIR = PROJECT_ROOT / "dataset" / "Bhutanese_Food_Data"  # the original photos (only ever read, never changed)
CLEAN_DIR = PROJECT_ROOT / "dataset" / "processed"          # cleaned, de-duplicated RGB JPEG copies
SPLIT_DIR = PROJECT_ROOT / "dataset" / "splits"             # train/ val/ test/ folders built from CLEAN_DIR

# Raw folder name -> class label ("slug"). The slugs match backend/app/services/dishes.py for the
# dishes the backend already knows, so the trained model plugs straight into the app.
CLASS_SLUGS = {
    "Bathup": "bathup",
    "Ema Datsi": "ema_datshi",
    "Goep": "goep",
    "Hoentey": "hoentay",
    "Jangbali": "jangbali",
    "Jasha_Maru": "jasha_maru",
    "Kewa Datsi": "kewa_datshi",
    "Khule": "khule",
    "Momo": "momo",
    "Phaksha Paa": "phaksha_paa",
    "Puta": "puta",
    "Shakam Paa": "shakam_paa",
    "Shamu Datsi": "shamu_datshi",
    "Thukpa": "thukpa",
    "Ting Momo": "ting_momo",
}
CLASS_NAMES = sorted(CLASS_SLUGS.values())  # the order of the model's output neurons (alphabetical)

random.seed(SEED)
np.random.seed(SEED)
sns.set_theme(style="whitegrid")
print("Project root:", PROJECT_ROOT)
print(len(CLASS_NAMES), "classes:", CLASS_NAMES)
""")

# =============================================================================
md(r"""
## 2. Exploratory data analysis

Before changing anything we look at what we have: how many photos per dish, which file formats,
what sizes and colour modes. This tells us which preprocessing steps are needed.

### 2.1 Images per class and per file format
""")

code(r"""
# List every file under the raw folder and attach its class label.
raw_files = sorted(p for p in RAW_DIR.rglob("*") if p.is_file())
raw_df = pd.DataFrame({
    "path": raw_files,
    "folder": [p.parent.name for p in raw_files],
    "ext": [p.suffix.lower().lstrip(".") for p in raw_files],
})
raw_df["label"] = raw_df["folder"].map(CLASS_SLUGS)

# Every folder must be in CLASS_SLUGS, otherwise its photos would silently get no label.
unknown = sorted(raw_df.loc[raw_df["label"].isna(), "folder"].unique())
assert not unknown, f"Folders missing from CLASS_SLUGS: {unknown}"

print(f"{len(raw_df)} files in {raw_df['label'].nunique()} classes\n")
display(pd.crosstab(raw_df["label"], raw_df["ext"], margins=True, margins_name="total"))
""")

code(r"""
# Bar chart of class sizes: is the dataset balanced?
counts = raw_df["label"].value_counts()
ax = counts.plot.barh(figsize=(8, 5), color="#4C72B0")
ax.invert_yaxis()
ax.set_xlabel("number of images")
ax.set_title("Raw images per class")
for i, v in enumerate(counts.values):
    ax.text(v + 1, i, str(v), va="center", fontsize=9)
plt.tight_layout()
plt.show()

print(f"Largest class {counts.idxmax()} ({counts.max()}), smallest {counts.idxmin()} ({counts.min()}): "
      f"imbalance ratio {counts.max() / counts.min():.1f}x")
""")

md(r"""
**Observation.** The classes are imbalanced (roughly 3x between the largest and smallest). Left
alone, a model would favour the big classes. Notebook 2 handles this with **class weights**, which
make mistakes on small classes cost more during training.

The files also come in five formats (JPEG, PNG, WebP, AVIF). TensorFlow's image decoder cannot read
WebP or AVIF, and many PNGs are stored with an alpha channel (RGBA) or a palette (P). So every image
must be converted to one common format: **3-channel RGB JPEG**.

### 2.2 Open every image: readability, colour mode, size, and a perceptual hash

A *perceptual hash* (pHash) is a 64-bit fingerprint of what an image *looks like*. Two copies of the
same photo get the same or almost the same hash even if one was resized or re-saved in a different
format, which is how we find duplicates in section 3.
""")

code(r"""
def to_rgb(im: Image.Image) -> Image.Image:
    # Convert any PIL image to plain 3-channel RGB.
    # Images with transparency (RGBA, LA, palette) are flattened onto a white background
    # instead of letting PIL drop the alpha channel (which can turn transparent areas black).
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        background = Image.new("RGB", im.size, (255, 255, 255))
        background.paste(im, mask=im.getchannel("A"))
        return background
    return im.convert("RGB")


def inspect_image(path: Path) -> dict:
    # Open one image and return its properties. Unreadable files are reported, not raised.
    try:
        with Image.open(path) as im:
            fmt, mode = im.format, im.mode
            im = ImageOps.exif_transpose(im)  # rotate phone photos the way the camera intended
            rgb = to_rgb(im)
        return {"readable": True, "format": fmt, "mode": mode,
                "width": rgb.width, "height": rgb.height,
                "phash": imagehash.phash(rgb).hash.flatten()}  # 8x8 = 64 booleans
    except Exception as err:  # corrupt or truncated file
        return {"readable": False, "error": repr(err)}


info = pd.DataFrame([inspect_image(p) for p in raw_df["path"]])
raw_df = pd.concat([raw_df, info], axis=1)

print("Unreadable files:", int((~raw_df["readable"]).sum()))
display(raw_df.groupby(["format", "mode"]).size().rename("images").to_frame())
""")

code(r"""
# How big are the photos? Very small ones carry little detail; huge ones are slow to decode.
ok = raw_df[raw_df["readable"]]
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].scatter(ok["width"], ok["height"], s=8, alpha=0.5)
axes[0].set(xscale="log", yscale="log", xlabel="width (px)", ylabel="height (px)",
            title="Image dimensions (log scale)")
axes[1].hist(ok["width"] / ok["height"], bins=40, color="#55A868")
axes[1].set(xlabel="aspect ratio (width / height)", ylabel="images", title="Aspect ratios")
plt.tight_layout()
plt.show()

display(ok[["width", "height"]].describe().round(0).T)
print(f"Images with the shorter side below {MIN_SIDE}px:",
      int((ok[["width", "height"]].min(axis=1) < MIN_SIDE).sum()))
""")

code(r"""
# One sample photo per class, to get a feel for the data.
fig, axes = plt.subplots(3, 5, figsize=(15, 9))
for ax, label in zip(axes.flat, CLASS_NAMES):
    path = raw_df.loc[raw_df["label"] == label, "path"].iloc[0]
    with Image.open(path) as im:
        ax.imshow(to_rgb(ImageOps.exif_transpose(im)))
    ax.set_title(label)
    ax.axis("off")
plt.suptitle("One example per class", fontsize=14)
plt.tight_layout()
plt.show()
""")

# =============================================================================
md(r"""
## 3. Data cleaning

Steps, in order:

1. **Drop unreadable files** (none were found above, but the check stays in case new photos are added).
2. **Drop tiny images** whose shorter side is under `MIN_SIDE` pixels.
3. **Remove duplicates.** If the same photo appears twice and one copy lands in training while the
   other lands in test, the test score is inflated: the model is "tested" on a photo it has already
   memorised. We group images whose pHash distance is at most `DUP_HAMMING` and keep only the
   largest copy. If one duplicate group contains *different* labels, the label is ambiguous, so the
   whole group is dropped.
4. **Group near-duplicates.** Photos that are merely very similar (e.g. two shots of the same plate)
   are kept, but given a shared *group id* so the split in section 4 puts them on the same side.
5. **Standardise the files**: EXIF rotation applied, converted to RGB, longest side shrunk to
   `MAX_SIDE`, saved as JPEG into `dataset/processed/<class>/`.

### 3.1 Readability and size filter
""")

code(r"""
df = raw_df[raw_df["readable"]].copy()
too_small = df[["width", "height"]].min(axis=1) < MIN_SIDE
print(f"Dropping {too_small.sum()} image(s) smaller than {MIN_SIDE}px:")
display(df.loc[too_small, ["path", "width", "height"]])
df = df[~too_small].reset_index(drop=True)
print("Images left:", len(df))
""")

md(r"""
### 3.2 Duplicate detection

We compare every image's hash with every other image's hash. The Hamming distance (number of the 64
bits that differ) is 0 for identical photos and around 32 for unrelated ones.
""")

code(r"""
# Pairwise Hamming distances between all perceptual hashes, as an N x N matrix.
H = np.stack(df["phash"].to_numpy())             # shape (N, 64), booleans
dist = (H[:, None, :] != H[None, :, :]).sum(-1)  # shape (N, N), values 0..64

# Distribution of the distances between every pair of images: duplicates sit at the far left.
pair_d = dist[np.triu_indices(len(df), k=1)]
print("Number of image pairs at each distance 0..16:", np.bincount(pair_d, minlength=17)[:17])

# Images within DUP_HAMMING of each other form a "duplicate cluster" (connected components,
# so if A~B and B~C then A, B and C are one cluster).
_, df["dup_cluster"] = connected_components(csr_matrix(dist <= DUP_HAMMING), directed=False)
cluster_size = df.groupby("dup_cluster")["path"].transform("size")
n_labels = df.groupby("dup_cluster")["label"].transform("nunique")

print("Duplicate clusters (2+ copies of the same photo):", df.loc[cluster_size > 1, "dup_cluster"].nunique())
print("Images involved:", int((cluster_size > 1).sum()))
print("Clusters that mix different labels (ambiguous, dropped):", df.loc[n_labels > 1, "dup_cluster"].nunique())
""")

code(r"""
# Show a few duplicate clusters so we can confirm they really are the same photo.
# Clusters with conflicting labels are shown first.
dup_ids = list(df.loc[n_labels > 1, "dup_cluster"].unique())
dup_ids += [c for c in df.loc[cluster_size > 1, "dup_cluster"].unique() if c not in dup_ids]
dup_ids = dup_ids[:6]
fig, axes = plt.subplots(len(dup_ids), 2, figsize=(6, 3 * len(dup_ids)), squeeze=False)
for row, cid in zip(axes, dup_ids):
    members = df[df["dup_cluster"] == cid].head(2)
    for ax, (_, m) in zip(row, members.iterrows()):
        with Image.open(m["path"]) as im:
            ax.imshow(to_rgb(ImageOps.exif_transpose(im)))
        ax.set_title(f"{m['folder']}/{m['path'].name}\n{m['width']}x{m['height']}", fontsize=8)
        ax.axis("off")
plt.suptitle("Examples of detected duplicates (left vs right)")
plt.tight_layout()
plt.show()
""")

code(r"""
# Keep one image per duplicate cluster (the highest-resolution one), and drop ambiguous clusters.
conflicting = df[n_labels > 1]
if len(conflicting):
    print("Dropped because the same photo is filed under different dishes:")
    display(conflicting[["path", "label", "dup_cluster"]].sort_values("dup_cluster"))

df["pixels"] = df["width"] * df["height"]
clean_df = (df[n_labels == 1]
            .sort_values("pixels", ascending=False)
            .groupby("dup_cluster").head(1)
            .sort_values(["label", "path"])
            .reset_index(drop=True))
print(f"{len(df)} -> {len(clean_df)} images after removing {len(df) - len(clean_df)} duplicate/ambiguous files")
""")

code(r"""
# Near-duplicate groups among the images we kept. They stay in the dataset, but every member of a
# group must end up in the same split (train, val or test).
H = np.stack(clean_df["phash"].to_numpy())
dist = (H[:, None, :] != H[None, :, :]).sum(-1)
_, clean_df["group"] = connected_components(csr_matrix(dist <= GROUP_HAMMING), directed=False)

group_sizes = clean_df["group"].value_counts()
print("Near-duplicate groups with 2+ images:", int((group_sizes > 1).sum()),
      "| largest group:", int(group_sizes.max()), "images")

# Groups whose members carry DIFFERENT labels are worth a manual look: either two dishes simply
# look alike, or the same photo was filed under the wrong dish. They are kept (and stay in one split).
mixed = clean_df.groupby("group")["label"].transform("nunique") > 1
if mixed.any():
    print("\nNear-duplicates with different labels (check these by hand):")
    for _, g in clean_df[mixed].groupby("group"):
        print("  " + "  <->  ".join(f"{p.parent.name}/{p.name}" for p in g["path"]))
""")

md(r"""
### 3.3 Write the cleaned dataset

Each kept image is rotated per EXIF, converted to RGB, shrunk so its longest side is at most
`MAX_SIDE` (never enlarged), and saved as a high-quality JPEG with a clean file name such as
`ema_datshi/ema_datshi_0001.jpg`. The originals are never touched.
""")

code(r"""
def reset_dir(path: Path) -> None:
    # Delete and recreate a generated folder. Guarded so it can only ever touch
    # dataset/processed or dataset/splits, never the raw photos.
    assert path.parent == PROJECT_ROOT / "dataset" and path.name in {"processed", "splits"}, path
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)


reset_dir(CLEAN_DIR)
clean_df["n"] = clean_df.groupby("label").cumcount() + 1
clean_paths = []
for row in clean_df.itertuples():
    out = CLEAN_DIR / row.label / f"{row.label}_{row.n:04d}.jpg"
    out.parent.mkdir(exist_ok=True)
    with Image.open(row.path) as im:
        img = to_rgb(ImageOps.exif_transpose(im))
    img.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)  # shrink only, keeps aspect ratio
    img.save(out, "JPEG", quality=95)
    clean_paths.append(out)
clean_df["clean_path"] = clean_paths

summary = pd.DataFrame({"raw": raw_df["label"].value_counts(),
                        "after cleaning": clean_df["label"].value_counts()})
summary["removed"] = summary["raw"] - summary["after cleaning"]
display(summary.sort_index())
print("Total:", len(raw_df), "->", len(clean_df))
""")

# =============================================================================
md(r"""
## 4. Train / validation / test split

* **Train** (~70%): the model learns from these.
* **Validation** (~15%): checked after every epoch to tune learning rate, early stopping and to pick
  the best model. The model never trains on them.
* **Test** (~15%): touched only once, at the very end, to report the final score.

`StratifiedGroupKFold` keeps every class's proportion roughly the same in each split (*stratified*)
while never splitting a near-duplicate group across two splits (*group*). We use it twice: first to
carve off the test set, then to split the remainder into train and validation.
""")

code(r"""
# Step 1: test set (1 fold out of ~7 is about 15%).
outer = StratifiedGroupKFold(n_splits=round(1 / TEST_FRACTION), shuffle=True, random_state=SEED)
trainval_idx, test_idx = next(outer.split(clean_df, clean_df["label"], clean_df["group"]))

# Step 2: validation set from what is left (1 fold out of ~6 of the remaining 85% is about 15% overall).
trainval = clean_df.iloc[trainval_idx]
inner = StratifiedGroupKFold(n_splits=round((1 - TEST_FRACTION) / VAL_FRACTION), shuffle=True, random_state=SEED)
train_rel, val_rel = next(inner.split(trainval, trainval["label"], trainval["group"]))

clean_df["split"] = "test"
clean_df.loc[trainval.index[train_rel], "split"] = "train"
clean_df.loc[trainval.index[val_rel], "split"] = "val"

# Safety check: no near-duplicate group may appear in more than one split.
assert (clean_df.groupby("group")["split"].nunique() == 1).all(), "a group leaked across splits"

split_counts = pd.crosstab(clean_df["label"], clean_df["split"])[["train", "val", "test"]]
split_counts.loc["TOTAL"] = split_counts.sum()
display(split_counts)
print((clean_df["split"].value_counts(normalize=True) * 100).round(1).astype(str) + " %")
""")

code(r"""
# Copy each image into dataset/splits/<split>/<class>/ so Keras can read it by folder.
reset_dir(SPLIT_DIR)
for row in clean_df.itertuples():
    dest = SPLIT_DIR / row.split / row.label / row.clean_path.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(row.clean_path, dest)

# Manifest: which original file became which cleaned file, and which split it is in.
manifest = clean_df[["path", "clean_path", "label", "split", "group"]].copy()
manifest["path"] = manifest["path"].map(lambda p: p.relative_to(PROJECT_ROOT).as_posix())
manifest["clean_path"] = manifest["clean_path"].map(lambda p: p.relative_to(PROJECT_ROOT).as_posix())
manifest.to_csv(SPLIT_DIR / "manifest.csv", index=False)

# Dataset summary that notebook 2 reads (class order, split sizes).
dataset_info = {
    "class_names": CLASS_NAMES,
    "split_sizes": clean_df["split"].value_counts().to_dict(),
    "images_per_class": {s: clean_df[clean_df["split"] == s]["label"].value_counts().sort_index().to_dict()
                         for s in ["train", "val", "test"]},
    "raw_images": len(raw_df),
    "clean_images": len(clean_df),
}
(SPLIT_DIR / "dataset_info.json").write_text(json.dumps(dataset_info, indent=2))
print("Splits written to", SPLIT_DIR)
print(json.dumps(dataset_info["split_sizes"]))
""")

md(r"""
## Summary

The dataset is now cleaned (RGB JPEG, EXIF-corrected, no tiny images), free of duplicate photos and
of photos filed under two different dishes, and split into train / validation / test without any
near-duplicate crossing between splits. Continue with **`02_model_training.ipynb`**.
""")


# #############################################################################
#  NOTEBOOK 2: MODEL TRAINING
# #############################################################################
notebook("02_model_training")

md(r"""
# Bhutanese Food Recognition, Part 2: Model Training and Comparison

Trains, evaluates and compares three classifiers on the dataset prepared by
`01_data_preprocessing.ipynb` (run that notebook first).

| # | Model | Why it is here |
|---|-------|----------------|
| 1 | **Custom CNN** (from scratch) | Baseline: how well does a CNN we design ourselves do on our own small dataset? |
| 2 | **MobileNetV2** (ImageNet transfer learning) | Lightweight and fast; suited to a small dataset and limited compute. |
| 3 | **EfficientNetB0** (ImageNet transfer learning) | Balances size and accuracy; compared against the other two. |

**Steps**

1. Setup
2. Input pipeline: resizing, batching, caching, class weights, MixUp
3. Data augmentation
4. Training and evaluation helpers
5. Model 1: Custom CNN
6. Model 2: MobileNetV2
7. Model 3: EfficientNetB0
8. Comparison of the three models
9. Pushing further: 5-fold cross-validation and a MobileNetV2 + EfficientNetB0 ensemble
10. Saving the final model and checking it loads the way the backend will use it
11. Conclusions

**Target:** at least **80%** test accuracy, macro precision, macro recall and macro F1.

The training settings used below (learning rates, how much of each pretrained network to unfreeze,
MixUp, augmentation strength) were chosen in separate tuning runs (`tuning/exp.py`) that looked at the
**validation** set only, and section 9 uses 5-fold cross-validation on train + validation
(`tuning/cv.py` has the same experiments as a script). The test set is only used in this notebook,
to report scores.
""")

md(r"""
## 1. Setup

### 1.1 Imports
""")

code(r"""
# Environment variables must be set BEFORE TensorFlow is imported.
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # hide TensorFlow's INFO/WARNING start-up messages
# CUDA's asynchronous allocator returns freed GPU memory properly. Without it, training many models in one
# notebook (section 9 trains 14) fragments the GPU memory until it runs out.
os.environ["TF_GPU_ALLOCATOR"] = "cuda_malloc_async"

import gc

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display
from PIL import Image

from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)

import tensorflow as tf
import keras
from keras import layers

print("TensorFlow:", tf.__version__, "| Keras:", keras.__version__)
gpus = tf.config.list_physical_devices("GPU")
print("GPU:", [g.name for g in gpus] if gpus else "none found, training runs on the CPU (slow)")
for g in gpus:
    tf.config.experimental.set_memory_growth(g, True)  # take GPU memory as needed, not all at once
""")

md(r"""
### 1.2 Configuration
""")

code(r"""
SEED = 42                 # one seed for weight initialisation, augmentation and shuffling
IMG_SIZE = (224, 224)     # MobileNetV2 and EfficientNetB0 were pretrained at 224x224; the custom CNN uses it too for a fair comparison
BATCH_SIZE = 32
LABEL_SMOOTHING = 0.1     # targets become 0.9 / 0.007 instead of 1 / 0: discourages over-confident memorising
MIXUP_ALPHA = 0.2         # strength of MixUp (section 2.2); 0.2 mostly blends a little, sometimes a lot
TARGET = 0.80             # the minimum score we want from every model

PROJECT_ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents]
                    if (p / "dataset" / "splits" / "dataset_info.json").is_file())
SPLIT_DIR = PROJECT_ROOT / "dataset" / "splits"      # written by notebook 1
MODEL_DIR = PROJECT_ROOT / "model" / "saved_models"  # trained .keras files, metrics and plots
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Class order comes from notebook 1, so labels mean the same thing everywhere.
dataset_info = json.loads((SPLIT_DIR / "dataset_info.json").read_text())
CLASS_NAMES = dataset_info["class_names"]
NUM_CLASSES = len(CLASS_NAMES)

keras.utils.set_random_seed(SEED)  # Python, NumPy and TensorFlow seeds in one call
sns.set_theme(style="whitegrid")
print(NUM_CLASSES, "classes | split sizes:", dataset_info["split_sizes"])
""")

# =============================================================================
md(r"""
## 2. Input pipeline

`keras.utils.image_dataset_from_directory` reads the split folders and, for every image:

* decodes the JPEG into an RGB array,
* **resizes it to 224x224** (bilinear),
* keeps pixel values as floats in **[0, 255]**,
* turns the folder name into a **one-hot label** (needed for label smoothing and MixUp).

Pixel *normalisation* is deliberately **not** done here. Each model does its own scaling as its first
layer (custom CNN: /255 to [0, 1]; MobileNetV2: to [-1, 1]; EfficientNetB0: built-in). That way the
saved `.keras` file contains its own preprocessing and the backend only has to resize to 224x224 and
pass raw RGB values.

For speed, decoded images are **cached** in memory after the first epoch, the training set is
**reshuffled every epoch**, and the next batch is **prefetched** while the current one trains.
""")

code(r"""
AUTOTUNE = tf.data.AUTOTUNE


def load_split(name: str, size=IMG_SIZE) -> tf.data.Dataset:
    # Read one split folder as an unbatched dataset of (image, one-hot label) pairs.
    return keras.utils.image_dataset_from_directory(
        SPLIT_DIR / name,
        labels="inferred",
        label_mode="categorical",  # one-hot vectors, in CLASS_NAMES order
        class_names=CLASS_NAMES,   # fixes the label order explicitly
        image_size=tuple(size),
        interpolation="bilinear",
        batch_size=None,           # batch later, after caching and shuffling
        shuffle=False,
    )


train_raw, val_raw, test_raw = load_split("train"), load_split("val"), load_split("test")
test_files = list(test_raw.file_paths)  # kept so we can show misclassified test photos later

train_cached = train_raw.cache()  # decoded training images, kept in memory
val_ds = val_raw.cache().batch(BATCH_SIZE).prefetch(AUTOTUNE)
test_ds = test_raw.cache().batch(BATCH_SIZE).prefetch(AUTOTUNE)

# Read every split once, fully, to fill the caches. This matters: if the FIRST read of a cache stops
# early (e.g. taking one sample batch below), TensorFlow keeps only those few images in the cache.
for ds in (train_cached.batch(256), val_ds, test_ds):
    for _ in ds:
        pass
print("Cached:", sum(1 for _ in train_cached), "train images")

images, labels = next(iter(train_cached.batch(BATCH_SIZE)))
print("Batch shape:", images.shape, "| label shape:", labels.shape)
print(f"Pixel range: {float(tf.reduce_min(images)):.0f} to {float(tf.reduce_max(images)):.0f}")
""")

md(r"""
### 2.1 Class weights

`balanced` weights are `n_samples / (n_classes * n_samples_in_class)`: a class with half the average
number of photos gets weight ~2, so each of its mistakes counts double in the loss. They are attached
to every training example as a *sample weight* (this also works for MixUp's blended labels).
""")

code(r"""
y_train = np.concatenate([y.numpy().argmax(1) for _, y in train_cached.batch(256)])
weights = compute_class_weight("balanced", classes=np.arange(NUM_CLASSES), y=y_train)
CLASS_WEIGHT = tf.constant(weights, tf.float32)
display(pd.DataFrame({"train images": np.bincount(y_train, minlength=NUM_CLASSES),
                      "weight": weights.round(2)}, index=CLASS_NAMES))
""")

md(r"""
### 2.2 MixUp

**MixUp** blends two training photos into one (e.g. 80% of a momo photo + 20% of a thukpa photo) and
blends their labels the same way (0.8 momo, 0.2 thukpa). The model can no longer memorise individual
photos and learns smoother decision boundaries, which reduces overfitting on small datasets.
In the tuning runs it helped the Custom CNN and EfficientNetB0, but not MobileNetV2, so it is switched
on per model.
""")

code(r"""
def mixup(images, labels):
    # Blend every image (and label) in the batch with another random one from the same batch.
    # The mixing ratio lam ~ Beta(MIXUP_ALPHA, MIXUP_ALPHA), built from two Gamma samples.
    batch = tf.shape(images)[0]
    g1 = tf.random.gamma([batch], MIXUP_ALPHA)
    g2 = tf.random.gamma([batch], MIXUP_ALPHA)
    lam = g1 / (g1 + g2)
    partner = tf.random.shuffle(tf.range(batch))
    lam_img, lam_lab = tf.reshape(lam, [-1, 1, 1, 1]), tf.reshape(lam, [-1, 1])
    return (images * lam_img + tf.gather(images, partner) * (1 - lam_img),
            labels * lam_lab + tf.gather(labels, partner) * (1 - lam_lab))


def add_class_weight(images, labels):
    # Sample weight = class weight of the (possibly blended) label.
    return images, labels, tf.reduce_sum(labels * CLASS_WEIGHT, axis=1)


def make_train_ds(use_mixup: bool) -> tf.data.Dataset:
    # Shuffle -> batch -> (MixUp) -> attach class weights -> prefetch.
    ds = train_cached.shuffle(2048, seed=SEED, reshuffle_each_iteration=True).batch(BATCH_SIZE)
    if use_mixup:
        ds = ds.map(mixup, num_parallel_calls=AUTOTUNE)
    return ds.map(add_class_weight, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)


STEPS_PER_EPOCH = int(make_train_ds(False).cardinality())

# Show a few MixUp results.
mixed_x, mixed_y, _ = next(iter(make_train_ds(True)))
fig, axes = plt.subplots(1, 6, figsize=(18, 3.4))
for ax, img, lab in zip(axes, mixed_x, mixed_y):
    top = np.argsort(lab.numpy())[::-1][:2]
    ax.imshow(img.numpy().astype("uint8"))
    ax.set_title("\n".join(f"{CLASS_NAMES[i]} {lab[i]:.2f}" for i in top if lab[i] > 0.01), fontsize=9)
    ax.axis("off")
plt.suptitle("MixUp: blended photos and their blended labels")
plt.tight_layout()
plt.show()
""")

# =============================================================================
md(r"""
## 3. Data augmentation

With only ~50 training photos per class, a model can simply memorise them (overfitting).
Augmentation shows it a slightly different version of every photo each epoch, as if we had more data:
random flips, rotations, zooms and shifts, and changes of contrast and brightness.

Two strengths are used. The pretrained models get the **standard** set. The Custom CNN, which has to
learn everything from our photos alone, gets a **strong** set (vertical flips too, since many dishes
are shot from above; larger rotations, zooms and colour changes).

The augmentation layers are placed **inside** each model. Keras only applies them during training;
at prediction time they pass images through unchanged.
""")

code(r"""
def make_augmentation(strong: bool = False) -> keras.Sequential:
    # A fresh augmentation block (each model gets its own copy of these layers).
    if strong:
        return keras.Sequential([
            layers.RandomFlip("horizontal_and_vertical"),  # mirror left/right and up/down
            layers.RandomRotation(0.15),                   # up to +/-54 degrees
            layers.RandomZoom((-0.3, 0.1)),                # zoom in up to 30% or out up to 10%
            layers.RandomTranslation(0.15, 0.15),          # shift up to 15%
            layers.RandomContrast(0.3),
            layers.RandomBrightness(0.2, value_range=(0, 255)),
        ], name="augmentation_strong")
    return keras.Sequential([
        layers.RandomFlip("horizontal"),            # mirror left/right
        layers.RandomRotation(0.08),                # rotate by up to +/-8% of a full turn (about 29 degrees)
        layers.RandomZoom(0.15),                    # zoom in or out by up to 15%
        layers.RandomTranslation(0.1, 0.1),         # shift up to 10% vertically/horizontally
        layers.RandomContrast(0.2),                 # change contrast by up to 20%
        layers.RandomBrightness(0.15, value_range=(0, 255)),  # brighten/darken by up to 15%
    ], name="augmentation")


# One training photo and random augmented versions of it, standard (top) and strong (bottom).
sample = images[0:1]
fig, axes = plt.subplots(2, 7, figsize=(17, 5.2))
for row, strong in zip(axes, [False, True]):
    augment = make_augmentation(strong)
    row[0].imshow(sample[0].numpy().astype("uint8"))
    row[0].set_title(f"original\n{CLASS_NAMES[int(labels[0].numpy().argmax())]}", fontsize=9)
    for ax in row[1:]:
        ax.imshow(np.clip(augment(sample, training=True)[0].numpy(), 0, 255).astype("uint8"))
        ax.set_title("strong" if strong else "standard", fontsize=9)
    for ax in row:
        ax.axis("off")
plt.tight_layout()
plt.show()
""")

# =============================================================================
md(r"""
## 4. Training and evaluation helpers

Shared by all three models so they are trained and judged the same way.

* **Loss:** categorical cross-entropy with label smoothing, weighted by the class weights.
* **Optimiser:** **AdamW** (Adam with weight decay, which keeps weights small to reduce overfitting).
* **Cosine learning-rate schedule:** starts high and smoothly decays to almost zero, so training
  ends with small, careful steps.
* **KeepBestWeights:** after every epoch we check validation accuracy; at the end the weights from the
  best epoch are put back (like early stopping, but without guessing a patience value).
* **Evaluation** on the held-out test set: accuracy, top-3 accuracy, macro precision / recall / F1
  (macro = every class counts equally, important with imbalanced classes), a per-class report and a
  confusion matrix. We also record parameter count, file size and single-image prediction time.
""")

code(r"""
RESULTS = {}      # model name -> dict of metrics, filled by evaluate_model()
PREDICTIONS = {}  # model name -> (y_true, y_pred, probabilities) on the test set
HISTORIES = {}    # model name -> training curves


class KeepBestWeights(keras.callbacks.Callback):
    # Remember the weights of the epoch with the highest validation accuracy; restore them at the end.
    def __init__(self):
        super().__init__()
        self.best, self.best_epoch, self.best_weights = -1.0, 0, None

    def on_epoch_end(self, epoch, logs=None):
        if logs["val_accuracy"] > self.best:
            self.best, self.best_epoch = logs["val_accuracy"], epoch + 1
            self.best_weights = self.model.get_weights()

    def on_train_end(self, logs=None):
        self.model.set_weights(self.best_weights)
        print(f"Restored the weights of epoch {self.best_epoch} (validation accuracy {self.best:.3f})")


def cosine_schedule(peak_lr: float, epochs: int, warmup_epochs: int = 0):
    # Learning rate that (optionally) warms up linearly to peak_lr, then follows a cosine curve to ~0.
    if warmup_epochs:
        return keras.optimizers.schedules.CosineDecay(
            peak_lr / 20, decay_steps=epochs * STEPS_PER_EPOCH,
            warmup_target=peak_lr, warmup_steps=warmup_epochs * STEPS_PER_EPOCH)
    return keras.optimizers.schedules.CosineDecay(peak_lr, decay_steps=epochs * STEPS_PER_EPOCH)


def compile_model(model, optimizer) -> None:
    model.compile(optimizer=optimizer,
                  loss=keras.losses.CategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING),
                  metrics=["accuracy"])


def merge_histories(*histories) -> dict:
    # Join the History objects of several training phases into one dict of lists.
    merged = {}
    for h in histories:
        for key, values in h.history.items():
            merged.setdefault(key, []).extend(values)
    return merged


def plot_history(history: dict, title: str, phase_boundary: int | None = None) -> None:
    # Accuracy and loss curves for training vs validation.
    # (Training accuracy is measured on augmented / MixUp images, so it can sit below validation.)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for ax, metric in zip(axes, ["accuracy", "loss"]):
        ax.plot(history[metric], label="train")
        ax.plot(history[f"val_{metric}"], label="validation")
        if phase_boundary:
            ax.axvline(phase_boundary - 0.5, color="grey", ls="--", label="fine-tuning starts")
        ax.set(title=f"{title}: {metric}", xlabel="epoch", ylabel=metric)
        ax.legend()
    plt.tight_layout()
    plt.savefig(MODEL_DIR / f"{title}_history.png", dpi=120)
    plt.show()


def predict_dataset(model, ds):
    # True class indices and predicted probabilities for a whole dataset.
    y_true = np.concatenate([y.numpy().argmax(1) for _, y in ds])
    probs = model.predict(ds, verbose=0)
    return y_true, probs


def macro_scores(y_true, y_pred):
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return p, r, f1


def evaluate_model(model, name: str, train_seconds: float, epochs: int, val=None, test=None) -> None:
    # Score the model on validation and test data, plot its confusion matrix, save it to disk.
    # (val / test default to the 224x224 datasets of section 2; section 9 passes its own.)
    val = val_ds if val is None else val
    test = test_ds if test is None else test
    y_val, val_probs = predict_dataset(model, val)
    y_true, probs = predict_dataset(model, test)
    y_pred = probs.argmax(axis=1)
    PREDICTIONS[name] = (y_true, y_pred, probs)
    precision, recall, f1 = macro_scores(y_true, y_pred)
    top3 = np.mean([t in np.argsort(p)[-3:] for t, p in zip(y_true, probs)])

    # Time a single-image prediction (what the backend does per upload), after a warm-up.
    one = next(iter(test))[0][:1]
    for _ in range(5):
        model(one, training=False)
    start = time.perf_counter()
    for _ in range(30):
        model(one, training=False)
    latency_ms = (time.perf_counter() - start) / 30 * 1000

    path = MODEL_DIR / f"{name}.keras"
    model.save(path)

    RESULTS[name] = {
        "val_accuracy": accuracy_score(y_val, val_probs.argmax(1)),
        "val_macro_f1": macro_scores(y_val, val_probs.argmax(1))[2],
        "test_accuracy": accuracy_score(y_true, y_pred),
        "test_top3_accuracy": top3,
        "test_macro_precision": precision,
        "test_macro_recall": recall,
        "test_macro_f1": f1,
        "parameters": model.count_params(),
        "trainable_parameters": int(sum(np.prod(w.shape) for w in model.trainable_weights)),
        "file_size_mb": path.stat().st_size / 1e6,
        "latency_ms": latency_ms,
        "epochs": epochs,
        "train_minutes": train_seconds / 60,
    }
    print(pd.Series(RESULTS[name]).round(4).to_string(), "\n")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=3, zero_division=0))

    # Row-normalised confusion matrix: each row shows where that true class's photos ended up.
    cm = confusion_matrix(y_true, y_pred, labels=range(NUM_CLASSES), normalize="true")
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", xticklabels=CLASS_NAMES,
                yticklabels=CLASS_NAMES, cbar=False, annot_kws={"size": 7})
    plt.xlabel("predicted")
    plt.ylabel("true")
    plt.title(f"{name}: confusion matrix on the test set (row-normalised)")
    plt.tight_layout()
    plt.savefig(MODEL_DIR / f"{name}_confusion.png", dpi=120)
    plt.show()
""")

# =============================================================================
md(r"""
## 5. Model 1: Custom CNN (baseline, trained from scratch)

All weights start random, so this shows what our ~700 training photos can teach a network on their
own. The design is a small **residual network** (the idea behind ResNet):

* **Conv2D** (3x3 filters) learns local patterns; later stages use more filters (32 -> 256) to learn
  more complex features (edges -> textures -> parts of dishes).
* **BatchNormalization** keeps activations well-scaled, so training is faster and more stable.
* **Residual (skip) connections** add each block's input to its output. The block only has to learn
  a *correction*, and gradients flow straight back through the shortcut, so a deeper network trains
  reliably even from scratch.
* **Strided convolutions / MaxPooling** halve the spatial size, so later layers see a wider area.
* **GlobalAveragePooling** turns the final feature maps into one vector (far fewer parameters than
  `Flatten`, so less overfitting), followed by **Dropout** and a **softmax** output.

It uses strong augmentation plus MixUp, and trains for 300 epochs with a warm-up then cosine
learning-rate schedule: a from-scratch network needs far more passes over the data than a
pretrained one.
""")

code(r"""
def residual_block(x, filters: int, stride: int = 1):
    # Two 3x3 convolutions plus a shortcut connection. If the shape changes (more filters or
    # stride 2), the shortcut uses a 1x1 convolution so the two can be added.
    shortcut = x
    y = layers.Conv2D(filters, 3, strides=stride, padding="same", use_bias=False)(x)
    y = layers.BatchNormalization()(y)
    y = layers.Activation("relu")(y)
    y = layers.Conv2D(filters, 3, padding="same", use_bias=False)(y)
    y = layers.BatchNormalization()(y)
    if stride != 1 or shortcut.shape[-1] != filters:
        shortcut = layers.Conv2D(filters, 1, strides=stride, use_bias=False)(shortcut)
        shortcut = layers.BatchNormalization()(shortcut)
    return layers.Activation("relu")(layers.Add()([y, shortcut]))


def build_custom_cnn() -> keras.Model:
    inputs = keras.Input(shape=IMG_SIZE + (3,))
    x = make_augmentation(strong=True)(inputs)
    x = layers.Rescaling(1.0 / 255)(x)  # pixels [0, 255] -> [0, 1]

    # Stem: a strided conv and a max-pool cheaply reduce 224x224 -> 56x56.
    x = layers.Conv2D(32, 5, strides=2, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(3, strides=2, padding="same")(x)

    # Four stages of two residual blocks; each stage after the first halves the size and adds filters.
    for filters, stride in [(32, 1), (64, 2), (128, 2), (256, 2)]:  # 56 -> 56 -> 28 -> 14 -> 7
        x = residual_block(x, filters, stride)
        x = residual_block(x, filters)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="custom_cnn")


custom_cnn = build_custom_cnn()
custom_cnn.summary()
""")

code(r"""
# Train from scratch: 5 warm-up epochs up to a learning rate of 2e-3, then cosine decay over 300 epochs.
CNN_EPOCHS = 300
compile_model(custom_cnn, keras.optimizers.AdamW(cosine_schedule(2e-3, CNN_EPOCHS, warmup_epochs=5),
                                                 weight_decay=5e-4))

start = time.time()
cnn_history = custom_cnn.fit(make_train_ds(use_mixup=True), validation_data=val_ds, epochs=CNN_EPOCHS,
                             callbacks=[KeepBestWeights()], verbose=2)
cnn_seconds = time.time() - start
print(f"Training took {cnn_seconds / 60:.1f} min")
""")

code(r"""
# Learning curves, then test-set evaluation.
HISTORIES["custom_cnn"] = merge_histories(cnn_history)
plot_history(HISTORIES["custom_cnn"], "custom_cnn")
evaluate_model(custom_cnn, "custom_cnn", cnn_seconds, epochs=len(HISTORIES["custom_cnn"]["loss"]))
""")

# =============================================================================
md(r"""
## Transfer learning: how models 2 and 3 are trained

Both pretrained models are trained in **two phases**, the standard recipe for small datasets:

1. **Feature extraction (15 epochs).** The ImageNet-pretrained base (the convolutional layers) is
   **frozen**; only a new classification head (GlobalAveragePooling -> Dropout -> Dense softmax) is
   trained, with Adam at 1e-3. The base already knows general visual features (edges, textures,
   shapes) from 1.4 million ImageNet photos.
2. **Fine-tuning (40 epochs).** The **whole** base is unfrozen and trained together with the head at a
   low, cosine-decaying learning rate with AdamW, so the pretrained features adapt to Bhutanese dishes
   without being destroyed. (In tuning, unfreezing the whole base beat unfreezing only the top layers by
   3-4 points.) **BatchNormalization layers stay frozen** and the base runs with `training=False`,
   because statistics estimated on our small batches would wreck the pretrained ones.
""")

code(r"""
def build_transfer_model(base: keras.Model, preprocessing, name: str, size=IMG_SIZE,
                         strong_aug: bool = False) -> keras.Model:
    # Augmentation -> model-specific preprocessing -> frozen pretrained base -> new head.
    base.trainable = False
    inputs = keras.Input(shape=tuple(size) + (3,))
    x = make_augmentation(strong_aug)(inputs)
    if preprocessing is not None:
        x = preprocessing(x)
    x = base(x, training=False)  # training=False keeps BatchNorm in inference mode, even when fine-tuning
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)
    return keras.Model(inputs, outputs, name=name)


def train_transfer_model(model, base, name: str, fine_tune_lr: float, use_mixup: bool,
                         head_epochs: int = 15, fine_tune_epochs: int = 40):
    # Phase 1 (frozen base) then phase 2 (whole base unfrozen except BatchNorm).
    # Returns the merged history, the length of phase 1 and the training time in seconds.
    train_ds = make_train_ds(use_mixup)
    start = time.time()

    print(f"--- {name} phase 1: training the new head only ---")
    compile_model(model, keras.optimizers.Adam(1e-3))
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=head_epochs,
                   callbacks=[KeepBestWeights()], verbose=2)

    print(f"\n--- {name} phase 2: fine-tuning the whole base (BatchNorm frozen) ---")
    base.trainable = True
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
    n_bn = sum(isinstance(layer, layers.BatchNormalization) for layer in base.layers)
    n_weighted = sum(bool(layer.weights) for layer in base.layers)
    print(f"Unfrozen: all {n_weighted - n_bn} convolution/weight layers of the pretrained base are now trainable; "
          f"only its {n_bn} BatchNorm layers stay frozen | trainable parameters: "
          f"{sum(int(np.prod(w.shape)) for w in model.trainable_weights):,} of {model.count_params():,}")
    # Recompile so the change in trainable layers takes effect.
    compile_model(model, keras.optimizers.AdamW(cosine_schedule(fine_tune_lr, fine_tune_epochs),
                                                weight_decay=1e-4))
    h2 = model.fit(train_ds, validation_data=val_ds, epochs=fine_tune_epochs,
                   callbacks=[KeepBestWeights()], verbose=2)

    seconds = time.time() - start
    print(f"Training took {seconds / 60:.1f} min")
    return merge_histories(h1, h2), head_epochs, seconds
""")

# =============================================================================
md(r"""
## 6. Model 2: MobileNetV2

MobileNetV2 is built from *inverted residual blocks* with *depthwise separable convolutions*, which
need far fewer computations than ordinary convolutions, giving a small, fast model designed for phones
and other limited hardware.

We use the official **width multiplier 1.4** version (`alpha=1.4`): the same architecture with 40%
more filters in every layer, also pretrained on ImageNet. In tuning it beat the default `alpha=1.0`
version (about 80% vs 77.5% validation accuracy) while staying light (~4.4 M parameters).

MobileNetV2 expects pixels in **[-1, 1]**, so the preprocessing layer is
`Rescaling(1/127.5, offset=-1)` (exactly what `mobilenet_v2.preprocess_input` does, but as a layer that
is saved inside the model).
""")

code(r"""
mobilenet_base = keras.applications.MobileNetV2(input_shape=IMG_SIZE + (3,), alpha=1.4,
                                                include_top=False, weights="imagenet")
mobilenet = build_transfer_model(mobilenet_base,
                                 layers.Rescaling(1.0 / 127.5, offset=-1.0),  # [0, 255] -> [-1, 1]
                                 "mobilenetv2")
mobilenet.summary()
""")

code(r"""
# Fine-tuning learning rate 1e-4 (3e-4 made MobileNetV2 unstable in tuning); no MixUp (it did not help here).
mobilenet_hist, mobilenet_phase1, mobilenet_seconds = train_transfer_model(
    mobilenet, mobilenet_base, "mobilenetv2", fine_tune_lr=1e-4, use_mixup=False)
HISTORIES["mobilenetv2"] = mobilenet_hist
""")

code(r"""
plot_history(mobilenet_hist, "mobilenetv2", phase_boundary=mobilenet_phase1)
evaluate_model(mobilenet, "mobilenetv2", mobilenet_seconds, epochs=len(mobilenet_hist["loss"]))
""")

# =============================================================================
md(r"""
## 7. Model 3: EfficientNetB0

EfficientNet scales network depth, width and input resolution *together* using one compound
coefficient, found by neural architecture search. B0 is the smallest member (~4 M parameter base) and
uses MBConv blocks with squeeze-and-excitation attention. It is usually more accurate than MobileNetV2
for a modest increase in size and compute.

Keras's EfficientNet already contains its own rescaling and normalisation layers and expects pixels in
**[0, 255]**, so no extra preprocessing layer is added.
""")

code(r"""
effnet_base = keras.applications.EfficientNetB0(input_shape=IMG_SIZE + (3,), include_top=False,
                                                weights="imagenet")
effnet = build_transfer_model(effnet_base, None, "efficientnetb0")  # preprocessing is built in
effnet.summary()
""")

code(r"""
# Fine-tuning learning rate 3e-4 with MixUp: the best EfficientNetB0 setting in tuning.
effnet_hist, effnet_phase1, effnet_seconds = train_transfer_model(
    effnet, effnet_base, "efficientnetb0", fine_tune_lr=3e-4, use_mixup=True)
HISTORIES["efficientnetb0"] = effnet_hist
""")

code(r"""
plot_history(effnet_hist, "efficientnetb0", phase_boundary=effnet_phase1)
evaluate_model(effnet, "efficientnetb0", effnet_seconds, epochs=len(effnet_hist["loss"]))
""")

# =============================================================================
md(r"""
## 8. Comparing the three models

### 8.1 Summary table
""")

code(r"""
results_df = pd.DataFrame(RESULTS).T.astype(float)
results_df.index.name = "model"
results_df.to_csv(MODEL_DIR / "results.csv")

pct_cols = [c for c in results_df.columns if c.startswith(("val_", "test_"))]
display(results_df.style
        .format({**{c: "{:.1%}" for c in pct_cols},
                 "parameters": "{:,.0f}", "trainable_parameters": "{:,.0f}",
                 "file_size_mb": "{:.1f}", "latency_ms": "{:.1f}",
                 "epochs": "{:.0f}", "train_minutes": "{:.1f}"})
        .highlight_max(subset=pct_cols, color="#c6efce"))
""")

code(r"""
# Did every model reach the target on every headline metric?
headline = ["test_accuracy", "test_macro_precision", "test_macro_recall", "test_macro_f1"]
target_check = results_df[headline].map(lambda v: f"{v:.1%} {'PASS' if v >= TARGET else 'below'}")
print(f"Target: {TARGET:.0%} on each metric")
display(target_check)
""")

code(r"""
# Side-by-side bars of the main quality metrics.
metrics = ["test_accuracy", "test_top3_accuracy", "test_macro_precision", "test_macro_recall", "test_macro_f1"]
ax = results_df[metrics].T.plot.bar(figsize=(11, 4.5), width=0.8, rot=0)
ax.axhline(TARGET, color="firebrick", ls="--", lw=1, label=f"{TARGET:.0%} target")
ax.set_ylim(0, 1.05)
ax.set_ylabel("score")
ax.set_title("Test-set performance")
ax.set_xticklabels([m.replace("test_", "").replace("_", " ") for m in metrics])
for container in ax.containers:
    ax.bar_label(container, fmt="%.2f", fontsize=8)
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig(MODEL_DIR / "comparison_metrics.png", dpi=120)
plt.show()
""")

code(r"""
# Accuracy vs. cost: bigger is not always better.
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, col, label in zip(axes, ["parameters", "file_size_mb", "latency_ms"],
                          ["parameters", "file size (MB)", "latency per image (ms)"]):
    for name, row in results_df.iterrows():
        ax.scatter(row[col], row["test_accuracy"], s=90)
        ax.annotate(name, (row[col], row["test_accuracy"]), textcoords="offset points", xytext=(6, 4))
    ax.set(xlabel=label, ylabel="test accuracy", title=f"Accuracy vs {label}")
plt.tight_layout()
plt.show()
""")

code(r"""
# Per-class F1: which dishes does each model find easy or hard?
per_class = {name: precision_recall_fscore_support(y_true, y_pred, labels=range(NUM_CLASSES), zero_division=0)[2]
             for name, (y_true, y_pred, _) in PREDICTIONS.items()}
per_class_df = pd.DataFrame(per_class, index=CLASS_NAMES)
plt.figure(figsize=(7, 8))
sns.heatmap(per_class_df, annot=True, fmt=".2f", cmap="RdYlGn", vmin=0, vmax=1, cbar=False)
plt.title("Per-class F1 score on the test set")
plt.tight_layout()
plt.savefig(MODEL_DIR / "comparison_per_class_f1.png", dpi=120)
plt.show()
""")

code(r"""
# Overlay the validation accuracy curves of all three models.
plt.figure(figsize=(10, 4))
for name, hist in HISTORIES.items():
    plt.plot(hist["val_accuracy"], label=name)
plt.axhline(TARGET, color="firebrick", ls="--", lw=1, label=f"{TARGET:.0%} target")
plt.xlabel("epoch")
plt.ylabel("validation accuracy")
plt.title("Validation accuracy during training")
plt.legend()
plt.tight_layout()
plt.show()
""")

md(r"""
### 8.2 Choosing the best model

The best model is picked by **validation macro-F1**, not test accuracy: choosing by the test set would
quietly turn it into a second validation set and make the reported test score optimistic.
""")

code(r"""
best_name = results_df["val_macro_f1"].idxmax()
print("Best model by validation macro-F1:", best_name)
print(f"Its test accuracy: {results_df.loc[best_name, 'test_accuracy']:.1%}, "
      f"test macro-F1: {results_df.loc[best_name, 'test_macro_f1']:.1%}")
""")

code(r"""
# Where does the best model go wrong? Show misclassified test photos with its top guess.
y_true, y_pred, probs = PREDICTIONS[best_name]
wrong = np.flatnonzero(y_true != y_pred)
print(f"{len(wrong)} of {len(y_true)} test photos misclassified")
if len(wrong):
    shown = wrong[:15]
    cols = 5
    rows = int(np.ceil(len(shown) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(15, 3.3 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, shown):
        with Image.open(test_files[i]) as im:
            ax.imshow(im.convert("RGB"))
        ax.set_title(f"true: {CLASS_NAMES[y_true[i]]}\npred: {CLASS_NAMES[y_pred[i]]} ({probs[i].max():.0%})",
                     fontsize=9, color="firebrick")
    plt.suptitle(f"{best_name}: misclassified test photos")
    plt.tight_layout()
    plt.show()
""")

# =============================================================================
md(r"""
## 9. Pushing further: cross-validation and an ensemble

Sections 5-8 pick settings and epochs with a **142-photo validation set**. That is too small to be
reliable: one photo is 0.7%, and in tuning, changing *only the random seed* moved EfficientNetB0's
validation accuracy between 79% and 85%. That noise is why the models looked like 80-85% on
validation but scored 74-76% on the test set.

This section fixes the measurement first, then uses it to build a better final model:

1. **5-fold cross-validation** over train + validation together (844 photos). The photos are split
   into 5 folds, keeping every near-duplicate group inside one fold (`StratifiedGroupKFold`, using the
   groups from notebook 1) and keeping the dish proportions equal. Each model is trained on 4 folds and
   predicts the 5th, five times over, so **every one of the 844 photos is predicted by a model that
   never saw it** (an *out-of-fold* prediction). Scores over 844 photos are about 2.4x less noisy than
   over 142.
2. Models are trained for a **fixed** number of epochs (15 head + 40 fine-tuning, as before) with **no
   best-epoch picking**, so nothing is tuned on the photos being scored.
3. Compare MobileNetV2, EfficientNetB0 and their **ensemble** (the average of their two probability
   outputs), each with the best training method found for it (table below). Two different
   architectures make partly different mistakes, so averaging them cancels some errors out.
4. Retrain the winner on **all 844 photos** (20% more data than sections 6-7 had) and score it
   **once** on the untouched test set.

### Methods tried

Each row was cross-validated on the same 5 folds by `tuning/cv.py` (train + validation photos only;
the test set was never used). Changing one thing at a time from the baseline of sections 6-7:

| Method | EfficientNetB0 | MobileNetV2 |
|---|---|---|
| Baseline: whole base unfrozen except BatchNorm, 224 px, 40 fine-tuning epochs | 82.3% | 80.1% |
| Unfreeze **every** layer, BatchNorm included | 74.9% | 77.3% |
| Gradual unfreezing (top third of the base first, then all of it) | 81.8% | 81.4% |
| 80 fine-tuning epochs instead of 40 | 82.3% | 81.6% |
| Strong augmentation (vertical flips, larger rotation / zoom / colour changes) | 81.2% | 82.1% |
| CutMix instead of MixUp (pastes a patch of one photo into another) | 82.1% | 79.7% |
| EMA (averaging the weights over training) | 82.5% | 80.9% |
| **Higher resolution, 256x256** | **84.1%** | 83.1% (with strong augmentation) |

(Cross-validated accuracy over 844 photos; differences under ~1.5 points are within noise.)

* Unfreezing the BatchNorm layers clearly **hurts**: their statistics were estimated on 1.4 M ImageNet
  photos, and retuning them on ~675 photos destroys that. All other layers are unfrozen.
* **Resolution** is the biggest gain: at 256 px the models see more of the small details that separate
  look-alike dishes (e.g. Shakam Paa vs Phaksha Paa).
* MobileNetV2 also gains from **strong augmentation**; EfficientNetB0 does better with the standard set.
* Flipped-image test-time augmentation gained only 0.3 points (about 3 photos of 844), so it is not used.

So this section uses **EfficientNetB0 at 256 px** (standard augmentation, MixUp) and **MobileNetV2 at
256 px** (strong augmentation), batch size 16 to fit 256 px images in GPU memory.
""")

code(r"""
# All train + val photos with their labels and near-duplicate groups (from notebook 1's manifest).
manifest = pd.read_csv(SPLIT_DIR / "manifest.csv")
pool = manifest[manifest["split"].isin(["train", "val"])].reset_index(drop=True)
pool["file"] = [str(SPLIT_DIR / split / label / Path(path).name)
                for split, label, path in zip(pool["split"], pool["label"], pool["clean_path"])]
pool["y"] = pool["label"].map({name: i for i, name in enumerate(CLASS_NAMES)})
assert pool["y"].notna().all() and all(Path(f).is_file() for f in pool["file"])

# 5 folds: stratified by dish, and a near-duplicate group never spans two folds.
N_FOLDS = 5
pool["fold"] = -1
splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
for k, (_, idx) in enumerate(splitter.split(pool, pool["y"], groups=pool["group"])):
    pool.loc[idx, "fold"] = k
assert (pool.groupby("group")["fold"].nunique() == 1).all(), "a duplicate group spans two folds"

print(f"{len(pool)} photos | fold sizes: {pool['fold'].value_counts().sort_index().tolist()}")
display(pd.crosstab(pool["label"], pool["fold"]).rename(columns=lambda k: f"fold {k + 1}"))
""")

code(r"""
HEAD_EPOCHS, FINE_TUNE_EPOCHS = 15, 40


def free_memory() -> None:
    # Drop Keras's global state and Python's unreachable objects so their GPU memory is released.
    keras.backend.clear_session()
    gc.collect()


# The models of sections 5-7 are already saved to disk and scored; free their GPU memory first.
del custom_cnn, mobilenet, mobilenet_base, effnet, effnet_base
free_memory()

# The two pretrained architectures with their settings from sections 6 and 7.
ARCHS = {
    "mobilenetv2": dict(fine_tune_lr=1e-4, use_mixup=False, strong_aug=True, size=(256, 256), batch_size=16),
    "efficientnetb0": dict(fine_tune_lr=3e-4, use_mixup=True, strong_aug=False, size=(256, 256), batch_size=16),
}


def read_images(files, labels, size) -> tf.data.Dataset:
    # Decode exactly like image_dataset_from_directory (RGB, bilinear resize, float32 in [0, 255]),
    # cache, and read once fully so the cache holds every photo (see section 2).
    def read(path, label):
        img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        return tf.image.resize(img, size, method="bilinear"), tf.one_hot(label, NUM_CLASSES)
    ds = tf.data.Dataset.from_tensor_slices((np.asarray(files), np.asarray(labels, "int32")))
    ds = ds.map(read, num_parallel_calls=AUTOTUNE).cache()
    for _ in ds.batch(256):
        pass
    return ds


def make_fit_ds(cached, labels, use_mixup: bool, batch_size: int) -> tf.data.Dataset:
    # Like make_train_ds (section 2.2), with class weights computed from THESE training photos.
    weights = tf.constant(compute_class_weight("balanced", classes=np.arange(NUM_CLASSES), y=labels), tf.float32)
    ds = cached.shuffle(2048, seed=SEED, reshuffle_each_iteration=True).batch(batch_size)
    if use_mixup:
        ds = ds.map(mixup, num_parallel_calls=AUTOTUNE)
    ds = ds.map(lambda x, y: (x, y, tf.reduce_sum(y * weights, axis=1)), num_parallel_calls=AUTOTUNE)
    return ds.prefetch(AUTOTUNE)


def build_member(arch: str, name: str):
    # A fresh ImageNet-pretrained model of the given architecture, built as in sections 6 and 7 but
    # with this section's input size and augmentation strength.
    cfg = ARCHS[arch]
    shape = cfg["size"] + (3,)
    if arch == "mobilenetv2":
        base = keras.applications.MobileNetV2(input_shape=shape, alpha=1.4, include_top=False, weights="imagenet")
        preprocessing = layers.Rescaling(1.0 / 127.5, offset=-1.0)
    else:
        base = keras.applications.EfficientNetB0(input_shape=shape, include_top=False, weights="imagenet")
        preprocessing = None
    return build_transfer_model(base, preprocessing, name, cfg["size"], cfg["strong_aug"]), base


def fit_fixed(arch: str, name: str, cached, labels) -> keras.Model:
    # The same two phases as train_transfer_model, but for a FIXED number of epochs and with no
    # validation set: the final weights are kept, so no photo being scored influences training.
    cfg = ARCHS[arch]
    model, base = build_member(arch, name)
    ds = make_fit_ds(cached, labels, cfg["use_mixup"], cfg["batch_size"])
    steps = int(np.ceil(len(labels) / cfg["batch_size"]))
    compile_model(model, keras.optimizers.Adam(1e-3))
    model.fit(ds, epochs=HEAD_EPOCHS, verbose=0)
    base.trainable = True
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
    compile_model(model, keras.optimizers.AdamW(
        keras.optimizers.schedules.CosineDecay(cfg["fine_tune_lr"], FINE_TUNE_EPOCHS * steps), weight_decay=1e-4))
    model.fit(ds, epochs=FINE_TUNE_EPOCHS, verbose=0)
    return model
""")

md(r"""
### 9.1 Cross-validation (10 training runs: 5 folds x 2 architectures)
""")

code(r"""
OOF = {arch: np.zeros((len(pool), NUM_CLASSES)) for arch in ARCHS}  # out-of-fold probabilities
FOLD_ACC = {arch: [] for arch in ARCHS}
start = time.time()
for k in range(N_FOLDS):
    train_part, held_out = pool[pool["fold"] != k], pool[pool["fold"] == k]
    for arch in ARCHS:
        size = ARCHS[arch]["size"]
        train_cached = read_images(train_part["file"], train_part["y"], size)
        held_out_ds = read_images(held_out["file"], held_out["y"], size).map(lambda x, y: x).batch(64)
        model = fit_fixed(arch, f"{arch}_cv{k + 1}", train_cached, train_part["y"].to_numpy())
        OOF[arch][held_out.index] = model.predict(held_out_ds, verbose=0)
        FOLD_ACC[arch].append(np.mean(OOF[arch][held_out.index].argmax(1) == held_out["y"].to_numpy()))
        print(f"fold {k + 1}/{N_FOLDS}  {arch:<15} accuracy on its {len(held_out)} unseen photos: "
              f"{FOLD_ACC[arch][-1]:.3f}   ({(time.time() - start) / 60:.0f} min)")
        del model
        free_memory()
del train_cached, held_out_ds  # the last fold's decoded photos are no longer needed
free_memory()
""")

code(r"""
# Out-of-fold scores over all 844 photos: single models vs their ensemble.
y_pool = pool["y"].to_numpy()
cv_candidates = {**OOF, "ensemble": np.mean([OOF[a] for a in ARCHS], axis=0)}
cv_rows = {}
for name, probs in cv_candidates.items():
    pred = probs.argmax(1)
    precision, recall, f1 = macro_scores(y_pool, pred)
    cv_rows[name] = {"cv_accuracy": accuracy_score(y_pool, pred),
                     "cv_top3_accuracy": np.mean([t in np.argsort(p)[-3:] for t, p in zip(y_pool, probs)]),
                     "cv_macro_precision": precision, "cv_macro_recall": recall, "cv_macro_f1": f1}
cv_df = pd.DataFrame(cv_rows).T
cv_df.index.name = "model"
cv_df.to_csv(MODEL_DIR / "cv_results.csv")
display(cv_df.style.format("{:.1%}").highlight_max(color="#c6efce"))

# How much does the score depend on WHICH photos are held out?
fold_df = pd.DataFrame(FOLD_ACC, index=[f"fold {k + 1}" for k in range(N_FOLDS)])
display(fold_df.T.style.format("{:.1%}"))
print("Range of single-fold accuracies:", f"{fold_df.values.min():.1%} to {fold_df.values.max():.1%}",
      "- a 140-170 photo test set can land anywhere in a range like this.")

# The final model is chosen by cross-validated macro-F1 (never by the test set).
FINAL_CHOICE = cv_df["cv_macro_f1"].idxmax()
print("\nChosen by cross-validated macro-F1:", FINAL_CHOICE)
""")

md(r"""
### 9.2 The final model: retrained on all 844 photos, scored once on the test set

The chosen setup is retrained on **all** train + validation photos with the same fixed epochs, twice
per architecture with different random seeds (section 9's tuning showed a single run's score moves by
several points with the seed alone; averaging two runs removes much of that luck). The trained
networks are wrapped into **one** Keras model whose output is the average of their softmax outputs (a built-in `Average` layer), so the backend still loads a single `.keras` file
and uses exactly the same preprocessing as before.
""")

code(r"""
final_archs = list(ARCHS) if FINAL_CHOICE == "ensemble" else [FINAL_CHOICE]
FINAL_SEEDS = 2  # two copies of each network with different random seeds: averaging them removes seed luck
member_archs, members = [], []
all_cached = {}  # decoded photos, one copy per input size, shared by every member of that size
start = time.time()
for arch in final_archs:
    size = ARCHS[arch]["size"]
    if size not in all_cached:
        all_cached[size] = read_images(pool["file"], y_pool, size)
    for s in range(FINAL_SEEDS):
        keras.utils.set_random_seed(SEED + s)
        members.append(fit_fixed(arch, f"{arch}_full_seed{s + 1}", all_cached[size], y_pool))
        member_archs.append(arch)
        print(f"trained {members[-1].name} ({(time.time() - start) / 60:.0f} min)")
final_seconds = time.time() - start
del all_cached
free_memory()

# Fresh, never-compiled copies holding the trained weights, so the saved file contains no optimizer
# state (about 3x smaller).
clean_members = []
for arch, m in zip(member_archs, members):
    clean, _ = build_member(arch, m.name)
    clean.set_weights(m.get_weights())
    clean_members.append(clean)

# One input at the largest member size; a smaller member gets its photo resized down first.
FINAL_SIZE = max(ARCHS[arch]["size"] for arch in final_archs)
inputs = keras.Input(shape=FINAL_SIZE + (3,), name="image")
member_outputs = []
for arch, m in zip(member_archs, clean_members):
    size = ARCHS[arch]["size"]
    x = inputs if size == FINAL_SIZE else layers.Resizing(*size, interpolation="bilinear",
                                                         name=f"resize_for_{m.name}")(inputs)
    member_outputs.append(m(x))
outputs = layers.Average(name="average")(member_outputs) if len(member_outputs) > 1 else member_outputs[0]
final_model = keras.Model(inputs, outputs, name="final_model")
print("Members:", [m.name for m in members], f"| trained in {final_seconds / 60:.1f} min")

# The same test photos, loaded at the final model's input size.
final_val_ds = load_split("val", FINAL_SIZE).batch(BATCH_SIZE)
final_test_ds = load_split("test", FINAL_SIZE).batch(BATCH_SIZE)
evaluate_model(final_model, "final_model", final_seconds, epochs=HEAD_EPOCHS + FINE_TUNE_EPOCHS,
               val=final_val_ds, test=final_test_ds)
# The final model was trained ON the validation photos, so its validation scores mean nothing.
RESULTS["final_model"]["val_accuracy"] = RESULTS["final_model"]["val_macro_f1"] = np.nan
""")

code(r"""
# Test-set results: the three models of sections 5-7 vs the final model.
results_df = pd.DataFrame(RESULTS).T.astype(float)
results_df.index.name = "model"
results_df.to_csv(MODEL_DIR / "results.csv")
summary = results_df[["test_accuracy", "test_top3_accuracy", "test_macro_precision",
                      "test_macro_recall", "test_macro_f1"]]
display(summary.style.format("{:.1%}").highlight_max(color="#c6efce"))

print(f"Target: {TARGET:.0%} on each metric")
display(results_df[headline].map(lambda v: f"{v:.1%} {'PASS' if v >= TARGET else 'below'}"))

ax = summary.T.plot.bar(figsize=(12, 4.5), width=0.8, rot=0)
ax.axhline(TARGET, color="firebrick", ls="--", lw=1, label=f"{TARGET:.0%} target")
ax.set_ylim(0, 1.05)
ax.set_title("Test-set performance, including the final model")
ax.set_xticklabels([m.replace("test_", "").replace("_", " ") for m in summary.columns])
for container in ax.containers:
    ax.bar_label(container, fmt="%.2f", fontsize=7)
ax.legend(loc="lower right", fontsize=8)
plt.tight_layout()
plt.savefig(MODEL_DIR / "comparison_final.png", dpi=120)
plt.show()
""")

# =============================================================================
md(r"""
## 10. Save the deployment details and check the saved model

`model_info.json` records everything the backend (`backend/app/services/predictor.py`) needs to
reproduce the training preprocessing exactly. The model deployed is the **final model of section 9**
(chosen by cross-validation). Then we reload it from disk and
classify one test photo using **only PIL and NumPy**, the way the backend will.
""")

code(r"""
DEPLOY_NAME = "final_model"
model_info = {
    "best_model": f"{DEPLOY_NAME}.keras",
    "best_model_description": (f"{FINAL_CHOICE} trained on all train + val photos "
                               f"({' + '.join(m.name for m in members)}, softmax outputs averaged); chosen by "
                               "5-fold cross-validated macro-F1"),
    "class_names": CLASS_NAMES,  # index i of the model output = CLASS_NAMES[i]
    "input_size": list(FINAL_SIZE),
    "preprocessing": (f"Convert to RGB, resize to {FINAL_SIZE[0]}x{FINAL_SIZE[1]} (bilinear, no crop), float32 "
                      f"pixels in [0, 255], shape (1, {FINAL_SIZE[0]}, {FINAL_SIZE[1]}, 3). Do NOT normalise: "
                      "the model scales pixels internally."),
    "results": {name: {k: float(v) for k, v in r.items()} for name, r in RESULTS.items()},
    "cross_validation": {name: {k: float(v) for k, v in r.items()} for name, r in cv_rows.items()},
    "versions": {"tensorflow": tf.__version__, "keras": keras.__version__},
}
(MODEL_DIR / "model_info.json").write_text(json.dumps(model_info, indent=2))
print(json.dumps({k: v for k, v in model_info.items() if k != "results"}, indent=2))
""")

code(r"""
# Reload the best model from disk and classify a test photo with the backend's recipe.
loaded = keras.models.load_model(MODEL_DIR / f"{DEPLOY_NAME}.keras")

photo = test_files[0]
with Image.open(photo) as im:
    x = np.asarray(im.convert("RGB").resize(FINAL_SIZE, Image.Resampling.BILINEAR), dtype="float32")[None]
probs = loaded.predict(x, verbose=0)[0]

print("Photo:", Path(photo).relative_to(PROJECT_ROOT).as_posix())
for i in np.argsort(probs)[::-1][:3]:
    print(f"  {CLASS_NAMES[i]:<14} {probs[i]:.1%}")
""")

md(r"""
## 11. Conclusions

**Data.** Cleaning reduced 1,058 raw files to 985 images: 64 duplicate copies were removed (they
would have leaked training photos into the test set) and 6 photos filed under two different dishes
were dropped. The 702 / 142 / 141 split never lets a near-duplicate cross between splits.

**Test-set results (141 photos, never used for any decision; each photo = 0.7%):**

| Model | Accuracy | Macro precision | Macro recall | Macro F1 | Top-3 accuracy |
|---|---|---|---|---|---|
| Custom CNN (scratch, baseline) | 53.9% | 59.8% | 54.8% | 53.5% | 83.7% |
| MobileNetV2 (224 px, section 6) | 77.3% | 76.2% | 75.2% | 74.4% | 92.2% |
| EfficientNetB0 (224 px, section 7) | 74.5% | 73.8% | 73.0% | 72.0% | 90.8% |
| **Final model: 2x MobileNetV2 + 2x EfficientNetB0 at 256 px (section 9)** | **81.6%** | **81.8%** | **79.3%** | **79.5%** | **94.3%** |

**5-fold cross-validation of the final setup (all 844 train + validation photos, each predicted by a
model that never saw it):**

| Model | Accuracy | Macro precision | Macro recall | Macro F1 | Top-3 accuracy |
|---|---|---|---|---|---|
| MobileNetV2, 256 px, strong augmentation | 83.2% | 82.8% | 82.1% | 82.1% | 95.7% |
| EfficientNetB0, 256 px | 82.9% | 83.7% | 81.1% | 81.5% | 96.4% |
| **Ensemble** | **84.7%** | **84.8%** | **83.2%** | **83.5%** | **96.7%** |

1. **The 80% target is met.** The final model reaches **81.6% test accuracy** (115 of 141 photos) and
   81.8% macro precision. Macro recall (79.3%) and macro F1 (79.5%) are just under 80% on the test
   set; on the far larger cross-validation (844 photos, 6x the test set) **every metric is above 80%**
   (83-85%).
2. **Unfreezing the pretrained layers is essential**, but not all of them. Both networks are fine-tuned
   with every convolution layer unfrozen (about 4 M trainable parameters each). Also unfreezing the
   BatchNorm layers cost 3-7 points in cross-validation, so those stay frozen (section 9 table).
3. **What improved the models.** Out of eight methods tried with cross-validation, the clear gains were
   a **higher input resolution (256 px)** for both networks and **strong augmentation** for
   MobileNetV2. Gradual unfreezing, longer training, CutMix and EMA made no reliable difference.
   **Averaging the two architectures** (an ensemble) added another 1.5-2 points: they make partly
   different mistakes.
4. **Transfer learning is decisive.** The pretrained networks beat the from-scratch CNN by 20-28
   points: with ~50 photos per dish, the Custom CNN memorises its training photos but cannot learn
   features that generalise.
5. **The test set is small, so single-model scores move between runs.** Across the 10
   cross-validation runs, the same setup scored anywhere from 79.3% to 89.3% on different 169-photo
   folds, and sections 6-7 give slightly different test scores each time they are re-run. That is
   why the final model was chosen by cross-validation, not by the test set, and why it is an ensemble
   of four networks (averaging removes most of that run-to-run luck).
6. **Top-3 accuracy is 94%**: the correct dish is almost always among the app's three suggestions.
7. **Hardest dishes:** Hoentay (recall 40%), Shakam Paa (56%, usually predicted as Phaksha Paa, both
   dried meat with chillies), Jasha Maru and Shamu Datshi (60%). These are also the classes with the
   fewest photos (5-10 in the test set, so each photo moves their recall by 10-20 points). Jangbali,
   Puta and Ting Momo are recognised perfectly, Khule almost.

**Notes on the final model.** It is one `.keras` file (71 MB) holding the four networks and an
`Average` layer. The backend must now resize photos to **256x256** (recorded in `model_info.json`);
everything else is unchanged. One prediction takes about 0.6 s on this machine. Its validation
scores are 100% only because it was trained on the validation photos, and its "trainable parameters"
figure refers to the saved inference copy; neither number is meaningful.

**What would improve the scores further:** more photos of the weak, easily confused dishes (Hoentay,
Shakam Paa, Phaksha Paa, Goep, Jasha Maru), ideally real photos rather than web images of the same
plate, and a review of the near-duplicates with different labels listed in notebook 1.
""")


# #############################################################################
if __name__ == "__main__":
    here = Path(__file__).parent
    for name, cells in NOTEBOOKS.items():
        nb = nbf.v4.new_notebook()
        nb["cells"] = cells
        nb["metadata"] = {
            "kernelspec": {"name": "python3", "display_name": "Python 3 (ipykernel)", "language": "python"},
            "language_info": {"name": "python"},
        }
        nbf.write(nb, here / f"{name}.ipynb")
        print(f"wrote {name}.ipynb ({len(cells)} cells)")
