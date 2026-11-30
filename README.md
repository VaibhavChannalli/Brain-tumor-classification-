# Brain Tumour MRI Classification: CNN vs Transformer vs Hybrid

**Four-class brain MRI classification** (glioma, meningioma, pituitary, no tumour) using transfer learning. The project compares a fine-tuned VGG16, a fine-tuned ViT-B/16 and a dual-branch VGG16 + ViT hybrid, with Grad-CAM to show where each model looks.

**The question:** does adding global self-attention (ViT) to a CNN's local texture features help on a small medical-imaging dataset, and at what training cost?

## Results

All three models were evaluated on the same held-out test split of 716 images. The numbers are copied from each notebook's saved output.

| Model | Epochs | Test accuracy | Macro F1 |
|---|---|---|---|
| VGG16 (conv blocks 1–4 frozen) | 20 | 98.74% | 0.99 |
| ViT-B/16 (last 4 blocks trainable) | 20 | 99.16% | 0.99 |
| **Hybrid VGG16 + ViT-B/16** | **15** | **99.16%** | **0.99** |

Hybrid model, per class:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Glioma | 0.99 | 0.99 | 0.99 | 162 |
| Meningioma | 0.98 | 0.98 | 0.98 | 178 |
| No tumour | 1.00 | 1.00 | 1.00 | 200 |
| Pituitary | 0.99 | 0.99 | 0.99 | 176 |

The hybrid matches ViT's accuracy with 5 fewer epochs. Meningioma is the hardest class for every model.

## Hybrid architecture

```mermaid
flowchart LR
    I[MRI 224x224] --> V[VGG16 features<br/>blocks 1-4 frozen] --> VP[avg pool → Linear 512→256]
    I --> T[ViT-B/16<br/>CLS token] --> TP[Linear 768→256]
    VP --> F[concat 512]
    TP --> F
    F --> H[MLP head + dropout] --> O[4 classes]
```

Grad-CAM is computed on the last VGG conv layer (7×7 grid) for the CNN and hybrid models. The ViT notebook uses attention rollout.

## Method

- **Data:** the 7,153-image four-class brain MRI dataset, loaded with `torchvision.datasets.ImageFolder`.
- **Split:** stratified 80 / 10 / 10 train / validation / test (`StratifiedShuffleSplit`, seed 42). The best epoch is picked on validation, and the test set is evaluated once.
- **Augmentation (train only):** horizontal flip, ±10° rotation, colour jitter. Validation and test images are only resized and normalised.
- **Training:** AdamW (lr 1e-4, weight decay 1e-4), cross-entropy with label smoothing 0.1, cosine-annealing schedule, batch size 16, ImageNet-pretrained weights.
- **Reproducibility:** seeds fixed for Python, NumPy and PyTorch, with deterministic cuDNN.

## Repository layout

```
notebooks/
  01_vgg16.ipynb               VGG16 baseline + Grad-CAM
  02_vit_b16.ipynb             ViT-B/16 + attention rollout + Gradio demo
  03_hybrid_vgg16_vit.ipynb    dual-branch hybrid + Grad-CAM
docs/paper.pdf                 write-up of the study
```

## Running

The notebooks were written for Google Colab with a GPU.

1. Open a notebook in Colab and select a GPU runtime.
2. Put the dataset zip in your Google Drive and update `DRIVE_ZIP` in the config cell to its path.
3. Run all cells. Trained weights (`*.pth`) are git-ignored.

To run locally, install `requirements.txt`, skip the Drive-mount cell and point `TRAIN_DIR` at the extracted dataset.

## Limitations and threats to validity

- **Possible duplicates across splits.** Public four-class brain MRI collections are known to contain near-duplicate scans. The split here is done at image level, not patient level, so near-identical images may sit on both sides. Accuracies near 99% should be read with that in mind. A deduplication pass (perceptual hashing) before splitting is the most important next step.
- **One split, one seed.** The models were compared on a single split with no confidence intervals. The 0.4-point gap between VGG16 and the other two is within what seed-to-seed variation could produce.
- **No external test set.** All images come from one source collection, so these results don't show how the models would do on scans from a different hospital or scanner.
- Research code only. It is not a medical device or a diagnostic tool.

## Future work

- Deduplicate with perceptual hashing, then re-run all three models over 5 seeds and report the mean ± std
- Evaluate on an external MRI dataset
- Move the shared training loop out of the notebooks into a small `src/` package

## License

Code is MIT (see [LICENSE](LICENSE)). The dataset is not redistributed here and remains under its original license.
