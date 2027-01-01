# Facial expression classification

[Open project2.ipynb](project2.ipynb) in Jupyter or Colab. This notebook trains a CNN on labeled face crops. It predicts a dataset category. Facial appearance cannot establish how a person feels.

## Run

Use Python 3.13 with a fresh environment and launch Jupyter from this folder.

```sh
python -m pip install tensorflow==2.20.0 opencv-python numpy scikit-learn matplotlib seaborn ipywidgets jupyterlab
python -m jupyter lab
```

1. Place a trusted `expression.zip` beside the notebook or set `ARCHIVE`. Colab prompts for a ZIP if the file is missing. Hosted uploads send files to the runtime. Use a local kernel for private data.
2. Include `train/<class>/image.png` and `test/<class>/image.png` under one common root. Supply two or more matching classes, at least five unique training crops per class and one test crop each. Use separate people across splits when possible.
3. Run the cells in order. The loader reads images in memory, skips identical resized crops within a class and split, and rejects duplicates across labels or splits. Remove conflicting copies at the source. Similar photos and repeat subjects can still leak across splits.
4. Review class counts, validation curves, held-out macro F1, individual class errors and the confusion matrix. Only training images contribute to class weights and the stratified validation split. Reserve the test set for final reporting.
5. Keep both files in the printed `expression-*` directory. Download them before ending a Colab runtime. The notebook reloads `model.keras` and checks prediction parity. Use `metadata.json` for ordered labels, scores and input settings. Feed grayscale batches shaped (N, 48, 48, 1) in the 0–255 range. Scaling happens inside the model.

## Optional demos

Set IMAGE to a consented local picture before running the image cell. OpenCV requires one detected face. The demo returns “Not sure” below a provisional 0.60 score. Scores are uncalibrated. Select a threshold on validation data before real use. Clear sensitive outputs before saving or sharing.

Run the music widget cell alone to choose or clear a style preference without a dataset or camera. It suggests styles only. It has no playback, tracking or manager reporting. Notebook environments may persist outputs or widget state. Keep participation voluntary and avoid using predictions for employment decisions.

## Verification and limits

A one-epoch smoke run with 30 synthetic images exercised training, evaluation, export and reload, duplicate rejection, blank-image handling and widget callbacks. Synthetic results carry no evidence of real-world accuracy. Before a pilot, evaluate on independent consented examples across lighting, pose and relevant groups. Record sample counts, missed faces, error rates and abstentions. Do not infer demographic labels from photos.
