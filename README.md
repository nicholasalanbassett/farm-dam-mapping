# Mapping farm dams with Sentinel-1 and Sentinel-2

BSc Honours research project in Geoinformatics, Stellenbosch University (2026), by **Nicholas Bassett**.
Supervised by Dr J. Kemp and Dr K. Loggenberg.

Small farm dams are numerous, change from season to season and are hard to keep track of. This project tests how well they can be mapped automatically in the Western Cape from free Sentinel imagery. It compares four traditional machine-learning classifiers with a U-Net convolutional neural network, using three input scenarios:

| Scenario | Features |
|---|---|
| **Sentinel-1 only** (SAR) | VV, VH, VV/VH ratio, Radar Vegetation Index (processed in SNAP) |
| **Sentinel-2 only** (optical) | Blue, Green, Red, NIR, NDVI, NDWI |
| **Fused** | All 10 features stacked |

The study area is a 59 × 55 km scene at 10 m resolution (UTM 34S).

![Map comparison](figures/map_comparison.png)

*Three example patches. The U-Net map closely follows the reference dams, while Random Forest and SVM flag scattered false dams in built-up areas and along field edges, including 299 dam pixels in a patch that has no dams. Note: the U-Net prediction mosaic covers training as well as test patches, so the held-out numbers below are the fair comparison.*

## Key findings

- **High scores did not mean good maps.** On held-out sample points, all four classifiers scored F1 0.98–0.99 with the fused data (best: SVM, 0.992). On the full map, the traditional models over-predicted dams, by up to 28 times. The U-Net produced the most realistic maps.
- **Qualitative checks matter alongside the metrics.** The point-sample scores alone would have picked the wrong model for mapping.
- **Sentinel-1 added almost nothing.** Fusing SAR with optical improved F1 by at most 0.006 (U-Net: +0.0004), so Sentinel-2 alone is enough for this task. SAR on its own was clearly weaker.

![F1 comparison](figures/f1_comparison.png)

*The two panels use different test sets, so compare scenarios within a panel, not across them. The machine-learning models are scored on balanced sample points. The U-Net is scored on every pixel in the test patches, where dams are only about 0.3% of pixels.*

## Results

**Machine learning: test F1 on held-out sample points** ([full table](results/ml/test_metrics.csv))

| Model | S1 only | S2 only | Fused |
|---|---|---|---|
| Random Forest | 0.903 | 0.985 | 0.986 |
| SVM | 0.917 | 0.987 | **0.992** |
| kNN | 0.906 | 0.981 | 0.987 |
| XGBoost | 0.915 | 0.986 | 0.985 |

**U-Net: accuracy on all 3.8 million test pixels** ([full table](results/unet/test_accuracy_summary.csv))

| Scenario | Overall accuracy | Kappa | Dam F1 | Dam IoU | Dam precision | Dam recall |
|---|---|---|---|---|---|---|
| S1 only | 0.998 | 0.650 | 0.651 | 0.483 | 0.734 | 0.585 |
| S2 only | 0.999 | 0.805 | 0.806 | 0.674 | 0.775 | 0.838 |
| Fused | 0.999 | 0.805 | 0.806 | 0.675 | 0.825 | 0.787 |

The near-perfect overall accuracy is driven by the non-dam class. Kappa and the dam-class scores are the meaningful numbers.

## Method

**Machine learning** ([notebook](notebooks/01_ml_classifiers.ipynb))
- 131,034 labelled pixels, grouped into spatial clusters
- **Spatial hold-out:** 30% of clusters are set aside for testing (`GroupShuffleSplit`), so neighbouring pixels from one dam never appear in both training and testing
- **5-fold spatial cross-validation** (`StratifiedGroupKFold`) on the training set. Random Forest and XGBoost were run 100 times with different seeds to measure run-to-run stability.
- Every model and scenario is then used to classify the full scene

**U-Net** ([training](notebooks/02_unet_training.ipynb) · [prediction](notebooks/03_unet_spatial_prediction.ipynb) · [accuracy](notebooks/04_unet_accuracy_assessment.ipynb))
- 128 × 128 pixel patches, streamed from sharded TFRecord files
- 5-level U-Net with 32 starting filters, the Adam optimiser (learning rate 1e-4) and sparse categorical cross-entropy loss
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

The U-Net training and spatial prediction notebooks (02 and 03) are based on code written by **Dr Jaco Kemp**, adapted here for the farm-dam data. The accuracy assessment notebook (04) is adapted from his example. The machine-learning workflow (01) and the analysis are my own.

## Contact

[LinkedIn](https://www.linkedin.com/in/nicholasalanbassett) · [GitHub](https://github.com/nicholasalanbassett)
