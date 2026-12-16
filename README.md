# Pancreatic Cancer Image Classification

An exploratory Python project that trains a 3D convolutional neural network to distinguish imaging volumes labeled as pancreatic cancer from control volumes. The repository contains the pipeline code. Imaging data, trained weights, and clinical validation results are outside the scope of this repository.

## Project layout

| Module | Purpose |
| --- | --- |
| [`convert.py`](pancreatic_cancer/convert.py) | Convert a cohort of DICOM series to NIfTI volumes |
| [`preprocess.py`](pancreatic_cancer/preprocess.py) | Resize a cohort of NIfTI volumes for the model |
| [`data.py`](pancreatic_cancer/data.py) | Load NIfTI and NumPy volumes and assign class labels |
| [`model.py`](pancreatic_cancer/model.py) | Define and compile the 3D CNN |
| [`train.py`](pancreatic_cancer/train.py) | Train the model and report evaluation metrics |

## Setup

From the repository root, use a Python version supported by TensorFlow and install the dependencies in a virtual environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run the pipeline

Keep the cancer and control cohorts in separate folders. If you start with DICOM, each input directory should contain one subdirectory per series.

```bash
python -m pancreatic_cancer.convert data/dicom/cancer data/nifti/cancer
python -m pancreatic_cancer.convert data/dicom/control data/nifti/control
```

If you already have NIfTI files, start here and pass the directories containing those files. Preprocessing resizes each volume to `(400, 400, 15, 1)` on a model input grid.

```bash
python -m pancreatic_cancer.preprocess data/nifti/cancer data/processed/cancer
python -m pancreatic_cancer.preprocess data/nifti/control data/processed/control
```

Train directly on the preprocessed NIfTI files. Training also accepts existing `.npy` arrays with the same shape. Use `--no-plots` to run without a graphical display.

```bash
python -m pancreatic_cancer.train \
  --cancer-dir data/processed/cancer \
  --control-dir data/processed/control
```

## Model and evaluation

The model uses two 3D convolution and max-pooling stages, followed by dense layers and a two-class softmax output. The training script holds out 30% of the supplied volumes for evaluation and uses 30% of the remaining volumes for validation and early stopping. It prints a classification report and a confusion matrix normalized by predicted class.

The script splits by volume. If multiple volumes come from the same patient, a patient-level split is needed to evaluate performance on unseen patients. The reported metrics describe the supplied data split.

## License

[MIT](LICENSE)
