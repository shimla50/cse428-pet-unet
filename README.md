# Joint Pet Segmentation and Breed Classification with U-Net and Attention U-Net

Multi-task deep learning on the Oxford-IIIT Pet dataset: one network segments the pet from the background and classifies its breed (37 classes) at the same time. A Base U-Net and an Attention U-Net are compared, each with a classification head on the encoder.

Course project for **CSE428 Image Processing**, BRAC University (Summer 2026).

![Prediction example: Attention U-Net](images/prediction_attention_unet.png)

---

## Task

1. **Segmentation:** binary pet-vs-background masks. The dataset's trimaps have three labels (foreground, background, boundary); boundary pixels were merged into the foreground.
2. **Classification:** 37 cat and dog breeds.
3. Both tasks are trained **jointly** in one network, sharing the encoder.

## Dataset

[Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/) (Parkhi et al., 2012): 7,390 images of 37 breeds, each with a pixel-level trimap.

| Split | Images |
| --- | --- |
| Train | 5,173 |
| Validation | 1,108 |
| Test | 1,109 |

The split is 70/15/15, stratified by breed (`random_state=42`).

![Dataset samples with mask overlay](images/dataset_samples.png)

## Models

| | Base U-Net | Attention U-Net |
| --- | --- | --- |
| Segmentation | U-Net ([Ronneberger et al., 2015](https://arxiv.org/abs/1505.04597)) | U-Net with attention gates on skip connections ([Oktay et al., 2018](https://arxiv.org/abs/1804.03999)) |
| Classification head | Attached to the encoder (bottleneck) output | Same head |
| Encoder | Trained from scratch | Trained from scratch |

**Training setup (both models):**

- Input size 256 × 256, ImageNet mean/std normalisation
- Loss: BCEWithLogits (segmentation) + CrossEntropy (classification), summed
- Optimizer: Adam, learning rate 1e-4, batch size 16, 10 epochs
- Augmentation: random horizontal flip (training set only)

## Results (test set)

| Metric | Base U-Net | Attention U-Net |
| --- | --- | --- |
| mIoU | **0.8275** | 0.8192 |
| Dice | **0.8870** | 0.8749 |
| Pixel accuracy | **0.9118** | 0.9096 |
| Classification accuracy | 0.3454 | **0.4067** |
| Precision (macro) | 0.5175 | **0.5283** |
| Recall (macro) | 0.3452 | **0.4066** |
| F1 (macro) | 0.3360 | **0.3794** |

The Base U-Net uses the weights from its final (10th) epoch; the Attention U-Net uses the epoch with the lowest validation loss. Train and validation results for both models are in the notebook.

![Base U-Net vs Attention U-Net](images/model_comparison.png)

| Base U-Net | Attention U-Net |
| --- | --- |
| ![Base U-Net prediction](images/prediction_base_unet.png) | ![Attention U-Net prediction](images/prediction_attention_unet.png) |
| ![Base U-Net loss](images/loss_base_unet.png) | ![Attention U-Net loss](images/loss_attention_unet.png) |

## Bonus tasks

### Bonus 1: classifier architectures

Three ImageNet-pretrained classifiers were trained on the same split, with the feature extractor frozen, for 3 epochs.

| Model | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| MobileNetV3-Small | 0.7890 | 0.8113 | 0.7888 | 0.7857 |
| EfficientNet-B0 | 0.8837 | 0.8870 | 0.8835 | 0.8827 |
| **DenseNet121** | **0.9179** | **0.9256** | **0.9179** | **0.9181** |

![Classifier comparison](images/bonus1_classifiers.png)

### Bonus 2: effect of augmentation

Base U-Net with and without horizontal flipping. All other settings were the same. Results are on the validation set after epoch 10.

| Metric | With augmentation | No augmentation |
| --- | --- | --- |
| mIoU | **0.8204** | 0.8139 |
| Dice | **0.8803** | 0.8778 |
| Classification accuracy | 0.3484 | **0.4729** |

## Key observations

- **Segmentation works well.** Both models reach a test Dice of about 0.88. Attention gates did not improve segmentation here.
- **Breed classification is the weak part.** The joint models reach 35–41% accuracy. The encoder is trained from scratch for only 10 epochs on about 5k images, while 37 breeds need fine-grained features. An ImageNet-pretrained DenseNet121 reaches 92%.
- **Attention U-Net classifies better** (+6.1 accuracy points). Its segmentation is slightly lower.
- **Horizontal flipping** helped segmentation slightly but not classification. Each setting was trained once, so part of this gap may be run-to-run variance.

## How to run

1. Open `cse428-pet-unet.ipynb` on [Kaggle](https://www.kaggle.com/) or Google Colab with a GPU.
2. Run the cells from top to bottom. The notebook downloads and extracts the dataset itself.
3. Dependencies: Python 3, PyTorch, torchvision, scikit-learn, NumPy, pandas, Pillow, matplotlib, tqdm.

The notebook was run across several Kaggle sessions, so its execution counts are not sequential.

## Repository structure

```
.
├── cse428-pet-unet.ipynb   # full code, training logs, results and figures
├── images/                 # figures used in this README
└── README.md
```

## Team

- Shimla Aktar
- Humaira Siddiqa

Course: CSE428 Image Processing, BRAC University, Summer 2026.

## References

- O. M. Parkhi, A. Vedaldi, A. Zisserman, C. V. Jawahar. *Cats and Dogs.* CVPR 2012.
- O. Ronneberger, P. Fischer, T. Brox. *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI 2015.
- O. Oktay et al. *Attention U-Net: Learning Where to Look for the Pancreas.* MIDL 2018.
