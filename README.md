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

## Results

| Features | Best model | Test accuracy | ROC-AUC |
|---|---|---|---|
| ResNet50 | Logistic Regression | 0.998 | 1.000 |
| LBP only | Random Forest | 0.951 | 0.986 |
| ResNet50 + LBP | SVM | 0.998 | 1.000 |

Best overall: ResNet50 + Logistic Regression, with 1 missed TB case out of 495
(recall 0.998) and no false alarms on 102 Normal images.

## Limitations
- Test set: 597 images (102 Normal, 495 TB), so the classes are imbalanced.
- A nearest-neighbour check found almost no near-duplicates between train and
  test (0.3% with cosine similarity > 0.98).
- Accuracy is very high, even for simple texture features. This may reflect
  differences between data sources (scanner, contrast) rather than the disease,
  so the model needs external validation before any real-world claim.
- Research/educational project, not a medical diagnostic tool.
