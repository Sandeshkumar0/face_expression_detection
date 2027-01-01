# Facial Expression Classification

A Google Colab notebook for training and evaluating a convolutional neural network on a folder-based facial-expression image dataset. The notebook keeps the dataset's test split untouched during training, reports held-out results, and includes a single-image prediction demo.

## Features

- Upload a ZIP dataset from Colab with separate `train/` and `test/` folders.
- Validate and load class-organized grayscale face images at 48 × 48 pixels.
- Create a stratified validation split from the training folder while reserving the test folder for final evaluation.
- Train a CNN with light data augmentation, early stopping, and learning-rate reduction.
- Plot training curves and a class confusion matrix, and print precision, recall, and F1 results.
- Upload one image, detect the largest face with OpenCV's Haar cascade, and show class probabilities.
- Save the trained model in Keras `.keras` format.

## Dataset layout

The uploaded ZIP should contain this structure. An optional enclosing folder is supported.

```text
expression/
├── train/
│   ├── angry/
│   ├── happy/
│   └── ...
└── test/
    ├── angry/
    ├── happy/
    └── ...
```

Each class folder contains image files. Training class folders define the label set. Matching folders should exist in the test split.

## Run in Google Colab

1. Open [project2.ipynb](project2.ipynb) in Google Colab.
2. Run the notebook from the first cell onward.
3. Upload the ZIP when prompted.
4. Review training and validation curves, then the final held-out test report.
5. Upload a face image in the prediction section.
6. Download `/content/facial_expression_model.keras` from the Colab file browser if you want to keep the model.

TensorFlow and the other dependencies are available in a standard Colab runtime. For local use, install TensorFlow, OpenCV, scikit-learn, Matplotlib, NumPy, and Seaborn.

## Interpretation and limitations

The output is a prediction of a facial-expression class learned from the dataset. It does not determine a person's internal emotional state. Predictions can be unreliable for faces, poses, lighting, demographics, or expressions underrepresented in the training data. Haar-cascade detection may miss faces or select the wrong region. Check class-level metrics and examples before relying on the model.

## Project files

- `project2.ipynb` contains data loading, training, evaluation, image prediction, and model export.
- `README.md` provides dataset and run instructions.
