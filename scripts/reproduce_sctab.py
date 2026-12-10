import sys
import faulthandler
faulthandler.enable()
import pyarrow.parquet as pq
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import lightning.pytorch as pl
import dask.dataframe as dd

from sklearn.metrics import classification_report
# Explicitly expose the authors' source code
REPO = Path(__file__).resolve().parents[1] / "references" / "scTab"
EVAL_DIR = REPO / "notebooks" / "model_evaluation"

print("Repository path:", REPO, flush=True)
print("Repository exists:", REPO.is_dir(), flush=True)

assert (REPO / "cellnet").is_dir(), "cellnet directory not found"

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(EVAL_DIR))

from cellnet.estimators import EstimatorCellTypeClassifier
from cellnet.models import TabnetClassifier
from utils import correct_labels

START = time.time()

PROJECT = Path.cwd()

DATA_PATH = PROJECT / "data" / (
    "merlin_cxg_2023_05_15_sf-log1p_minimal"
)

CKPT_PATH = (
    PROJECT / "models" / "scTab-checkpoints"
    / "scTab" / "run4"
    / "val_f1_macro_epoch=45_val_f1_macro=0.847.ckpt"
)

OUTPUT = Path(sys.argv[1])
OUTPUT.mkdir(parents=True, exist_ok=True)

print("=== SCTAB PARTIAL REPRODUCTION ===", flush=True)

print("Python:", sys.version)
print("PyTorch:", torch.__version__)
print("Lightning:", pl.__version__)
print("CUDA version:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())

if not torch.cuda.is_available():
    raise RuntimeError("GPU is not accessible")

print("GPU:", torch.cuda.get_device_name(0))
print("Dataset:", DATA_PATH)
print("Checkpoint:", CKPT_PATH)

assert DATA_PATH.is_dir()
assert CKPT_PATH.is_file()

pl.seed_everything(42)

# Step 1: Load ground-truth labels and ontology hierarchy

print("\nLoading test labels...", flush=True)

y_true = dd.read_parquet(
    str(DATA_PATH / "test"),
    columns="cell_type"
).compute().to_numpy().reshape(-1)

cell_type_hierarchy = np.load(
    DATA_PATH / "cell_type_hierarchy" / "child_matrix.npy"
)

print("Number of test cells:", len(y_true))
print("Observed cell types:", len(np.unique(y_true)))
print("Hierarchy shape:", cell_type_hierarchy.shape)

# Step 2: Initialize the authors' estimator

print("\nInitializing estimator...", flush=True)

estim = EstimatorCellTypeClassifier(str(DATA_PATH))

estim.init_datamodule(batch_size=1024)

# Step 3: Load original pretrained model

print("\nLoading pretrained scTab checkpoint...", flush=True)

estim.model = TabnetClassifier.load_from_checkpoint(
    str(CKPT_PATH),
    **estim.get_fixed_model_params("tabnet")
)

# Direct inference using the authors' pretrained model.
# Bypass the Merlin DataLoader and Lightning prediction loop.

BATCH_SIZE = 256
device = torch.device("cuda:0")

print("Moving pretrained model to GPU...", flush=True)

model = estim.model.to(device)
model.eval()

print("Model transferred successfully", flush=True)

prediction_batches = []
label_batches = []

test_files = sorted(
    (DATA_PATH / "test").glob("*.parquet")
)

assert test_files, "No test Parquet files found"

print("Test files:", len(test_files), flush=True)

processed = 0

with torch.no_grad():

    for test_file in test_files:

        print("Reading:", test_file, flush=True)

        parquet = pq.ParquetFile(str(test_file))

        for batch in parquet.iter_batches(
            batch_size=BATCH_SIZE,
            columns=["X", "cell_type"],
            use_threads=False
        ):

            x_col = batch.column(
                batch.schema.get_field_index("X")
            )

            label_col = batch.column(
                batch.schema.get_field_index("cell_type")
            )

            x = np.stack(
                x_col.to_numpy(zero_copy_only=False)
            ).astype(np.float32, copy=False)

            labels = np.asarray(
                label_col.to_numpy(zero_copy_only=False)
            ).reshape(-1)

            assert x.shape == (len(labels), model.gene_dim)
            assert np.isfinite(x).all()

            if processed == 0:
                print("First batch shape:", x.shape, flush=True)
                print("Transferring first batch...", flush=True)

            x_tensor = torch.from_numpy(
                np.ascontiguousarray(x)
            ).to(device)

            if processed == 0:
                print("Running first forward pass...", flush=True)

            probabilities = model.predict_cell_types(x_tensor)

            predictions = probabilities.argmax(
                dim=1
            ).cpu().numpy()

            prediction_batches.append(predictions)
            label_batches.append(labels)

            processed += len(labels)

            if processed == len(labels) or processed % 2048 == 0:
                print(
                    f"Processed {processed}/{len(y_true)} cells",
                    flush=True
                )

y_pred = np.concatenate(prediction_batches)
batch_labels = np.concatenate(label_batches)

assert len(y_pred) == len(y_true)
assert np.array_equal(batch_labels, y_true), (
    "Reference label ordering does not match"
)

print("Predictions generated:", len(y_pred), flush=True)
print("LABEL ORDER VERIFIED", flush=True)

# Step 5: Apply the authors' hierarchical correction

print("\nApplying cell ontology correction...", flush=True)

y_pred_corr = correct_labels(
    y_true,
    y_pred,
    cell_type_hierarchy
)

# Step 6: Calculate classification metrics

report = classification_report(
    y_true,
    y_pred_corr,
    output_dict=True,
    zero_division=0
)

raw_report = classification_report(
    y_true,
    y_pred,
    output_dict=True,
    zero_division=0
)

macro_f1 = float(report["macro avg"]["f1-score"])
raw_macro_f1 = float(raw_report["macro avg"]["f1-score"])
weighted_f1 = float(report["weighted avg"]["f1-score"])

published_f1 = 0.8295

metrics = {
    "model": "scTab",
    "checkpoint_run": 4,
    "dataset": DATA_PATH.name,
    "test_cells": int(len(y_true)),
    "observed_cell_types": int(len(np.unique(y_true))),
    "batch_size": BATCH_SIZE,
    "inference_backend": "PyArrow and direct PyTorch",
    "seed": 42,
    "published_macro_f1": published_f1,
    "reproduced_macro_f1": macro_f1,
    "uncorrected_macro_f1": raw_macro_f1,
    "weighted_f1": weighted_f1,
    "accuracy": float(report["accuracy"]),
    "ontology_corrected_predictions": int(
        np.sum(y_pred != y_pred_corr)
    ),
    "difference_percentage_points": (
        macro_f1 - published_f1
    ) * 100,
    "runtime_seconds": time.time() - START,
    "gpu": torch.cuda.get_device_name(0),
    "pytorch_version": torch.__version__
}

# Step 7: Save results

pd.DataFrame(report).T.to_csv(
    OUTPUT / "classification_report.csv"
)

pd.DataFrame(raw_report).T.to_csv(
    OUTPUT / "uncorrected_classification_report.csv"
)

pd.DataFrame({
    "true_label": y_true,
    "predicted_label": y_pred,
    "corrected_prediction": y_pred_corr
}).to_csv(
    OUTPUT / "predictions.csv",
    index=False
)

with open(OUTPUT / "metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("\n=== FINAL RESULTS ===")
print(json.dumps(metrics, indent=4))

print("\nREPRODUCTION COMPLETE", flush=True)
