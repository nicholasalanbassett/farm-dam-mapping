# Detecting small farm dams in the Western Cape with traditional classifiers and a U-Net using SAR and optical imagery

BSc Honours research project in Geoinformatics, Stellenbosch University (2026), by **Nicholas Bassett**.
Supervised by Dr J. Kemp and Dr K. Loggenberg.

Small farm dams store much of the Western Cape's irrigation water, yet many are missing from official records. This project tests how well they can be detected automatically from free Sentinel imagery. It compares four traditional machine-learning classifiers with a U-Net convolutional neural network, using three input configurations:

| Configuration | Features |
|---|---|
| **Sentinel-1 only** (SAR) | VV, VH, VV/VH ratio, Radar Vegetation Index (processed in SNAP) |
| **Sentinel-2 only** (optical) | Blue, Green, Red, NIR, NDVI, NDWI |
| **Combined** | All 10 features stacked |

The study area is a 59 × 55 km agricultural landscape between Cape Town and Malmesbury, at 10 m resolution (UTM 34S). Sentinel-1 data comes from nine acquisitions between June and September 2018, with multi-temporal speckle filtering. Sentinel-2 data is a cloud-free Level-2A image from 30 July 2018.

![Map comparison](figures/map_comparison.png)

*Three example patches. The U-Net map closely follows the reference dams, while Random Forest and SVM flag scattered false dams in built-up areas and along field edges, including 299 dam pixels in a patch that has no dams. Note: the U-Net prediction mosaic covers training as well as test patches, so the held-out numbers below are the fair comparison.*

## Key findings

- **High scores did not mean good maps.** On held-out sample points, the traditional classifiers scored dam-class F1 0.90–0.99 (best: SVM, combined, 0.992). Across the full study area, though, they classified 1.5–7.0% of pixels as dam, against a reference prevalence of about 0.25% (up to 28 times too much). The U-Net scored lower (F1 0.65–0.81) but classified only 0.27–0.31% as dam and produced the most realistic maps.
- **Qualitative checks matter alongside the metrics.** The point-sample scores alone would have picked the wrong model for mapping.
- **Sentinel-1 added almost nothing.** Adding SAR to optical improved F1 by a median of only +0.001 across cross-validation folds (Wilcoxon signed-rank test), so Sentinel-2 should be the primary input. SAR on its own was clearly weaker for every model.
- **The input data mattered more than the classifier.** In the Sentinel-2-only and combined configurations, the four classifiers were within 0.007 F1 of each other.

![F1 comparison](figures/f1_comparison.png)

*The two panels use different test sets, so compare configurations within a panel, not across them. The machine-learning models are scored on balanced sample points. The U-Net is scored on every pixel in the test patches, where dams are only about 0.3% of pixels.*

## Results

**Machine learning: test F1 on held-out sample points** ([full table](results/ml/test_metrics.csv))

| Model | S1 only | S2 only | Combined |
|---|---|---|---|
| Random Forest | 0.903 | 0.985 | 0.986 |
| SVM | 0.917 | 0.987 | **0.992** |
| kNN | 0.906 | 0.981 | 0.987 |
| XGBoost | 0.915 | 0.986 | 0.985 |

**U-Net: accuracy on all 3.8 million test pixels** ([full table](results/unet/test_accuracy_summary.csv))

| Configuration | Overall accuracy | Kappa | Dam F1 | Dam IoU | Dam precision | Dam recall |
|---|---|---|---|---|---|---|
| S1 only | 0.998 | 0.650 | 0.651 | 0.483 | 0.734 | 0.585 |
| S2 only | 0.999 | 0.805 | 0.806 | 0.674 | 0.775 | 0.838 |
| Combined | 0.999 | 0.805 | 0.806 | 0.675 | 0.825 | 0.787 |

The near-perfect overall accuracy is driven by the non-dam class. Kappa and the dam-class scores are the meaningful numbers.

## Method

**Machine learning** ([notebook](notebooks/01_ml_classifiers.ipynb))
- 131,034 labelled pixels (62,005 dam, 69,029 non-dam) in 1,371 spatial clusters
- **Spatial hold-out:** 30% of clusters are set aside for testing (`GroupShuffleSplit`), so neighbouring pixels from one dam never appear in both training and testing
- **5-fold spatial cross-validation** (`StratifiedGroupKFold`) on the training set. Random Forest and XGBoost were run 100 times with different seeds to measure run-to-run stability.
- SVM and kNN are standardised inside a pipeline fitted on the training folds only. Configurations are compared with a Wilcoxon signed-rank test on paired fold F1 scores.
- Every model and configuration is then used to classify the full scene

**U-Net** ([training](notebooks/02_unet_training.ipynb) · [prediction](notebooks/03_unet_spatial_prediction.ipynb) · [accuracy](notebooks/04_unet_accuracy_assessment.ipynb))
- 128 × 128 pixel patches split roughly 60/20/20 into training (697), validation (232) and test (233) sets. Training and validation patches were augmented ninefold with brightness changes, rotations, flips and a transpose.
- Four-level encoder-decoder (32 to 256 filters, 512-filter bottleneck) with skip connections, the Adam optimiser (learning rate 1e-4), batch size 4 and sparse categorical cross-entropy loss
- Because two of the nine training shards were unavailable, the models were trained on 4,776 augmented patches instead of the intended 6,273
- Trained for 100 epochs, keeping the checkpoint with the lowest validation loss
- Evaluated per pixel on the test patches: confusion matrix, overall accuracy, Kappa, MCC, and dam-class F1, IoU, precision and recall

## Repository structure

```
notebooks/
  01_ml_classifiers.ipynb            RF, SVM, kNN, XGBoost: spatial CV, testing and full-scene maps
  02_unet_training.ipynb             U-Net training pipeline
  03_unet_spatial_prediction.ipynb   Predict GeoTIFF tiles and mosaic them
  04_unet_accuracy_assessment.ipynb  Per-pixel test-set accuracy
results/
  ml/     Test metrics, cross-validation summary, feature importance
  unet/   Test accuracy, confusion matrices, training logs
figures/  Figures used in this README
environment.yml                      Conda environment (Python 3.10, TensorFlow 2.10)
```

## Running the code

The imagery, reference data, TFRecords and trained models are not included because of their size (several GB). The notebooks show the full workflow and their saved outputs. To re-run them, create the environment with `conda env create -f environment.yml` and point the file paths at the top of each notebook to your own data.

## Credits

The U-Net training and spatial prediction notebooks (02 and 03) are based on code written by **Dr Jaco Kemp**, adapted here for the farm-dam data. The accuracy assessment notebook (04) is adapted from his example. The machine-learning workflow (01) and the analysis are my own, developed with AI assistance (Claude, Anthropic), as declared in the article.

## Contact

[LinkedIn](https://www.linkedin.com/in/nicholasalanbassett) · [GitHub](https://github.com/nicholasalanbassett)
