# Fashion-MNIST classifier

A PyTorch CNN that classifies the 10 Fashion-MNIST clothing categories, plus the whole
pipeline around it: data checks, a baseline to compare against, evaluation, and saved
artifacts you can reload.

**Test accuracy: 92.97%** (10,000 held-out images, flip TTA).

![Confusion matrix on the test set](assets/confusion_matrix.png)

## Results

| Model | Validation | Test |
|---|---|---|
| Majority class | 10.00% | - |
| Logistic regression | 86.74% | - |
| CNN, single view | - | 92.78% |
| CNN, flip TTA | 94.16% | **92.97%** |

The CNN is 7.4 points better than the linear baseline. There is a small validation/test
gap (94.16 vs 92.97), partly because the checkpoint was picked on the validation split.

Per class on the test set:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Trouser | 0.996 | 0.987 | 0.992 |
| Bag | 0.987 | 0.995 | 0.991 |
| Sandal | 0.986 | 0.980 | 0.983 |
| Ankle boot | 0.980 | 0.964 | 0.972 |
| Sneaker | 0.953 | 0.977 | 0.965 |
| Dress | 0.915 | 0.944 | 0.929 |
| Pullover | 0.886 | 0.906 | 0.896 |
| Coat | 0.887 | 0.898 | 0.892 |
| T-shirt/top | 0.876 | 0.900 | 0.888 |
| Shirt | 0.827 | 0.746 | 0.784 |

Shirt is clearly the weak spot and gets confused with T-shirt, Coat and Pullover. That is
expected at 28x28 grayscale, those four look almost the same at that resolution.

## Layout

```
fashion-mnist-cnn/
├── src/fashion_cnn/
│   ├── config.py       # paths, classes, seed
│   ├── data.py         # loading, split, normalisation, integrity audit
│   ├── model.py        # FashionCNN
│   ├── train.py        # training loop, early stopping, checkpointing
│   ├── evaluate.py     # predict, flip TTA, confusion ranking
│   └── inference.py    # load a saved model and classify one image
├── tests/              # pytest suite for the package
├── scripts/
│   └── train.py        # command-line training entry point
├── notebooks/
│   └── fashion_mnist_cnn.ipynb   # EDA, baseline, training, evaluation
├── assets/             # figures used in this README
├── artifacts/          # trained weights, metadata, baseline model
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

## Setup

```powershell
git clone https://github.com/rashidsami10000-afk/fashion-mnist-cnn.git
cd fashion-mnist-cnn

py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# CPU wheels first, so pip does not pull a CUDA build
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

The dataset downloads itself the first time the notebook or pipeline runs.

## Running things

```powershell
# tests (10 tests, no training needed)
python -m pytest

# the notebook
jupyter lab notebooks/fashion_mnist_cnn.ipynb

# retrain from the command line
python scripts/train.py --epochs 25
```

Training takes roughly an hour on a 6-core laptop CPU, 25 epochs with early stopping.

## Using the trained model

```python
from fashion_cnn.inference import load_model, predict_image
from PIL import Image

model, meta = load_model("artifacts")
label, confidence, probs = predict_image(model, Image.open("shoe.png"), meta)
print(label, round(confidence, 3))
```

`artifacts/model_meta.json` stores the class names and the normalisation constants, so the
model is usable without importing any training code.

## How it was built

The notebook goes through it in order. A few decisions worth mentioning:

- Checked class balance before relying on accuracy. It is exactly even (6000 per class).
- Hashed all 70,000 images to look for duplicates and train/test leakage. Found none.
- Computed normalisation stats from the 55k fitting split only, never from validation or test.
- Trained a logistic regression baseline first, so the CNN gain means something.
- Kept the 10k test set untouched until the final section.
- Used a fixed, seeded split so the numbers are reproducible.

## Notes and limits

- Single model, single seed. No ensemble.
- The validation number is slightly optimistic because it is also used for checkpoint selection.
- Flip TTA gives about +0.2 points on test.
- More resolution or color would help the garment classes more than a bigger network.

Things I would try if I wanted to push further: train on train+val after fixing
hyperparameters, ensemble three seeds, or add random erasing. Each is worth a few tenths of
a point, and none of them are applied here.

## License

MIT. See [LICENSE](LICENSE).
