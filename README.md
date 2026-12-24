# Driver Drowsiness Detection

A beginner-friendly project that looks at a photo of a driver's face and predicts **drowsy** or **not drowsy**. It compares three neural networks, built with PyTorch:

1. **A small CNN** trained from zero
2. **MobileNetV2** with transfer learning
3. **AlexNet** with transfer learning

Everything is explained step by step in [drowsiness_detection.ipynb](drowsiness_detection.ipynb). You can read it on GitHub, charts and results included, without installing anything.

## Results

Tested on 6 drivers the models never saw during training:

| Model | Accuracy | Drowsy images caught (recall) |
|---|---|---|
| Always answer "drowsy" (reference) | 48% | 100% |
| Small CNN | 54% | 66% |
| MobileNetV2 | 48% | 27% |
| AlexNet | 53% | 45% |

**These models are not reliable on new people, so do not use them for real driver safety.**

The main lesson is why. The dataset is made of video frames from only 28 people. If the images are split at random, the same people land in both training and test, and the same small CNN scores **96%**. Split by driver, it drops to **54%**: it had learned to recognise the people and videos, not drowsiness.

## Run it yourself

You need Python 3.10 or newer (tested with 3.13), and about 6 GB of free disk space for the data, plus several GB for PyTorch. A GPU is optional but much faster: the full run took about 4 minutes on an NVIDIA RTX 2050.

Download or clone this repository, open a terminal in its folder, then:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook drowsiness_detection.ipynb
```

Run the cells from top to bottom. The first run downloads the dataset (2.7 GB) into `data/`; no Kaggle account was needed when this was written. If the download fails, get it from the Kaggle page below and unzip it into `data/ddd/`.

Your scores may differ by a few points.

## Dataset

[Driver Drowsiness Dataset (DDD)](https://www.kaggle.com/datasets/ismailnasri20/driver-drowsiness-dataset-ddd) by Ismail Nasri: about 41,800 face images (227 × 227 pixels), taken from the Real-Life Drowsiness Dataset videos. The notebook uses 1 frame in 5.

The images are not stored in this repository, apart from the few examples shown in the notebook. Kaggle lists the dataset's license as "Unknown", so check with its author before reusing the images.

The dataset's author asks users to cite this paper: *Detection and Prediction of Driver Drowsiness for the Prevention of Road Accidents Using Deep Neural Networks Techniques*, <https://doi.org/10.1007/978-981-33-6893-4_6>
