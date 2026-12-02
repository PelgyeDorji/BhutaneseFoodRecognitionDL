# Model

Two notebooks, run in order:

| Notebook | What it does | Writes |
|----------|--------------|--------|
| `notebooks/01_data_preprocessing.ipynb` | EDA, cleaning (RGB conversion, EXIF rotation, duplicate and mislabelled-duplicate removal), stratified duplicate-aware train/val/test split | `dataset/processed/`, `dataset/splits/` (+ `manifest.csv`, `dataset_info.json`) |
| `notebooks/02_model_training.ipynb` | Input pipeline, augmentation, class weights; trains and evaluates a Custom CNN, MobileNetV2 and EfficientNetB0; compares them; 5-fold cross-validation and the final MobileNetV2 + EfficientNetB0 ensemble (`final_model.keras`, the deployed model) | `saved_models/*.keras`, `results.csv`, `cv_results.csv`, `model_info.json`, plots |

`notebooks/build_notebooks.py` generates both notebooks from plain Python (edit it, then run it, to
change a cell).

## Running (Docker, with the GPU)

Native-Windows TensorFlow has no GPU support, and Windows Smart App Control blocks its DLLs, so
training runs in a Linux container with the NVIDIA GPU passed through (Docker Desktop + WSL2).

From the project root:

```powershell
docker compose -f model/docker-compose.yml up --build
```

Then in VS Code open a notebook, **Select Kernel → Select Another Kernel → Existing Jupyter Server**,
paste the `http://127.0.0.1:8888/lab?token=...` URL from the logs, and pick **Python 3 (ipykernel)**.

To run a notebook headless instead:

```powershell
docker run --rm --gpus all --shm-size=2g -v "${PWD}:/workspace" -w /workspace/model/notebooks bhutanese-food-trainer jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 02_model_training.ipynb
```

The notebooks also run in Google Colab (upload the project, `pip install imagehash`).

## Using a trained model in the backend

The model runs in the **model service** (`serve/`), the `model` service in the root
`docker-compose.yml`, because the backend can't import TensorFlow (see the root README). It mounts
`saved_models/` read-only and serves whatever `saved_models/model_info.json` names
(`final_model.keras`), so a retrained model only needs `docker compose restart model`.

Retraining from users' labelled photos (`retrain/worker.py`, see "Learning from users" in the root
README) adds `final_model_v2.keras`, `final_model_v3.keras`, ... here and moves `best_model` in
`model_info.json` to the newest promoted one; `base_model` stays `final_model.keras`, the model every
retrain starts from. Those retrained files are not committed.

`final_model.keras` is committed with Git LFS (install Git LFS before cloning, or run
`git lfs pull` afterwards); the single models (`custom_cnn.keras`, `mobilenetv2.keras`,
`efficientnetb0.keras`) are not committed, so rerun notebook 2 to recreate them.
`model_info.json` records the preprocessing contract the service follows:

- photos are first shrunk to at most 512 px (LANCZOS), as notebook 1 did; the backend does this
- then resized to the `input_size` (**256x256** for `final_model.keras`; 224x224 for the single
  models) with bilinear `tf.image.resize`, no crop; the service does this
- float32 pixels in **[0, 255]**, shape `(1, H, W, 3)`; **no normalisation** (each model scales
  pixels internally)
- output index `i` = `class_names[i]` (alphabetical slugs, all listed in `backend/app/services/dishes.py`)
