# TB Chest X-ray Classification

Pattern-recognition project that detects tuberculosis in chest X-rays by combining
deep features (ResNet50, ImageNet-pretrained) with classical texture features
(Local Binary Patterns), then comparing several classifiers.

## Pipeline
1. Load labelled train/test chest X-ray images (one sub-folder per class).
2. Extract 2048-d ResNet50 features (frozen backbone, global average pooling).
3. Extract uniform-LBP texture histograms; visualise Canny edges, LBP and contours.
4. Train Logistic Regression, SVM (RBF) and Random Forest on
   ResNet50, LBP, and ResNet50 + LBP features.
5. Report accuracy, ROC-AUC, classification report and confusion matrix.

## Dataset layout
The dataset is not included. Expected structure (zipped as `processed_dataset.zip`):

```
train/
  Normal/
  TB/
test/
  Normal/
  TB/
```

## Run
Open `notebooks/tb_classification.ipynb` in Google Colab (GPU runtime recommended),
update the Drive path to your dataset zip, and run all cells.

Local run: `pip install -r requirements.txt`, then remove the Colab-specific
Drive-mount cell and point `train_dir` / `test_dir` at your data.

## Notes
- Features are cached to Drive after the first run (~8 min on CPU).
- Make sure the train/test split is done per patient to avoid data leakage.
- Research/educational project; not a medical device.
