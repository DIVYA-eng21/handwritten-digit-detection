# Handwritten Digit Detection & Localization

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?logo=keras&logoColor=white)
![Accuracy](https://img.shields.io/badge/Accuracy-98.75%25-brightgreen)

## Overview

A deep learning-based object detection project that simultaneously classifies and localizes handwritten digits using a custom multi-output Convolutional Neural Network (CNN) built with TensorFlow and Keras.

The model extends traditional MNIST classification by predicting both the digit class and its bounding box coordinates within a larger image, implementing a multi-task learning approach.

## Key Features

- Custom CNN architecture built from scratch.
- Simultaneous digit classification and bounding box regression.
- Dynamic dataset generation with randomized digit positioning.
- Automated bounding box annotation.
- Efficient data pipeline using `tf.data`.
- Performance evaluation using Intersection over Union (IoU).
- Visualization of predicted and ground-truth bounding boxes.

## Model Architecture

```text
Input Image (75 × 75 × 1)
          │
    Conv2D (16)
    Average Pooling
          │
    Conv2D (32)
    Average Pooling
          │
    Conv2D (64)
    Average Pooling
          │
       Flatten
          │
    Dense (128, ReLU)
          │
    ┌─────┴──────────┐
    │                │
Classification   Bounding Box
 Dense (10)        Dense (4)
   Softmax          Linear
```

The model uses a shared CNN feature extractor with two independent output heads, optimized using Categorical Cross-Entropy and Mean Squared Error, respectively.

## Dataset & Training

| Parameter | Configuration |
|---|---|
| Dataset | MNIST |
| Training samples | 60,000 |
| Validation samples | 10,000 |
| Input size | 75 × 75 × 1 |
| Epochs | 20 |
| Batch size | 64 |
| Optimizer | Adam |

The original 28 × 28 MNIST images are randomly positioned within a 75 × 75 canvas, with corresponding bounding boxes generated automatically during preprocessing.

## Results

| Metric | Performance |
|---|---:|
| Classification Accuracy | **98.75%** |
| Localization Accuracy (IoU ≥ 0.6) | **94.49%** |
| Mean IoU | **0.8021** |
| Bounding Box MSE | 0.0008203 |
| Total Loss | 0.039213 |

### Prediction Visualization

![Model Predictions](results/predictions.png)

- Green: Ground-truth bounding box.
- Red: Predicted bounding box.

### Training Performance

![Classification Accuracy](results/classification_accuracy.png)

![Bounding Box Loss](results/bounding_box_loss.png)

## Tech Stack

- Python
- TensorFlow & Keras
- TensorFlow Datasets
- NumPy & Pandas
- Matplotlib & Pillow
- Jupyter Notebook

## Repository Structure

```text
├── object_detection_1.ipynb
├── models/
│   └── digit_detector.keras
├── results/
│   ├── predictions.png
│   ├── classification_accuracy.png
│   ├── bounding_box_loss.png
│   └── training_history.csv
├── requirements.txt
└── README.md
```

## Getting Started

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open `object_detection_1.ipynb` and execute the cells sequentially.

## Future Improvements

- Extend the model to multiple-object detection.
- Experiment with IoU-based bounding box loss functions.
- Evaluate performance on real-world images.
- Deploy the model through a FastAPI inference API.
- Develop an interactive prediction interface.

---

Built to explore computer vision, multi-task learning, and object localization using deep learning.