# MudraVision — AI-Powered Kathak Mudra Recognition

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0097A7)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-orange)
![License](https://img.shields.io/badge/License-MIT-blue)

## Overview

MudraVision is an AI-powered real-time hand gesture recognition system designed to identify 26 classical Indian dance mudras using computer vision and machine learning.

The project combines traditional Kathak dance knowledge with modern artificial intelligence techniques to explore the potential of technology in classical dance education, cultural preservation and gesture-based human-computer interaction.

Using a standard webcam, MudraVision detects 21 hand landmarks, extracts 288 geometric features and predicts the most likely mudra using a trained Extra Trees classifier.

## Key Features

- Real-time webcam-based hand gesture recognition.
- Recognition of 26 trained mudra classes.
- Detection of 21 hand landmarks using MediaPipe.
- Automatic hand cropping, padding and rotation-aware detection.
- Advanced geometric feature engineering.
- Comparison of four machine learning classifiers.
- Prediction confidence and top three predicted mudras.
- Prediction smoothing across consecutive video frames.
- Start, Stop, Capture Result and Run Again controls.
- Permanent recognition history storage using Google Drive.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| MediaPipe | Hand landmark detection |
| OpenCV | Image processing and visualization |
| NumPy | Numerical computations |
| Pandas | Dataset processing and analysis |
| Scikit-learn | Machine learning and evaluation |
| Matplotlib | Data visualization |
| ImageHash | Perceptual duplicate detection |
| Joblib | Model serialization and compression |
| Google Colab | Development and execution |
| JavaScript | Browser webcam integration |

## Dataset

The project uses an existing Kathak Hand Gestures Dataset containing labelled classical dance hand formations.

| Parameter | Value |
|---|---:|
| Original images | 1,569 |
| Original annotations | 1,667 |
| Cleaned images | 1,558 |
| Cleaned annotations | 1,653 |
| Successfully detected hand samples | 1,272 |
| Hand detection success rate | 76.95% |
| Mudra classes | 26 |
| Engineered features per sample | 288 |

Dataset sources:

- [Mendeley Data — Kathak Hand Gestures Dataset](https://data.mendeley.com/datasets/pr5t257td4/1)
- [Roboflow — Kathak Trainer Dataset](https://universe.roboflow.com/aniruddha-jmp5a/kathak-trainer/dataset/8)

## System Architecture

```mermaid
flowchart TD
    A[Labelled Mudra Dataset] --> B[Data Cleaning and EDA]
    B --> C[Hand Cropping and Preprocessing]
    C --> D[MediaPipe Landmark Detection]
    D --> E[21 Hand Landmarks]
    E --> F[Feature Normalization]
    F --> G[288 Geometric Features]
    G --> H[Machine Learning Training]
    H --> I[Model Evaluation and Selection]
    I --> J[Extra Trees Classifier]
    K[Live Webcam Input] --> L[Hand Detection and Cropping]
    L --> M[Feature Extraction]
    M --> J
    J --> N[Mudra Name and Confidence]
    N --> O[Capture and Testing History]
```

## Methodology

### 1. Dataset Preparation

- Parsed bounding box and polygon annotations.
- Converted polygon annotations into rectangular bounding boxes.
- Removed exact cross-split image duplicates using SHA-256 hashing.
- Identified potential near-duplicates using rotation-aware perceptual hashing.
- Visually audited and merged redundant bounding box annotations.

### 2. Hand Landmark Detection

MediaPipe extracts 21 landmarks representing the wrist, finger joints and fingertips.

Each landmark contains three coordinates: X, Y and Z.

### 3. Feature Engineering

The initial 63-dimensional feature representation was expanded to 288 geometric features.

| Feature category | Features |
|---|---:|
| Normalized landmark coordinates | 63 |
| Finger joint angles | 15 |
| Pairwise landmark distances | 210 |
| **Total** | **288** |

Normalization reduces sensitivity to hand position, size, in-plane rotation and mirrored orientation.

### 4. Machine Learning

Four classifiers were trained and compared:

- Random Forest
- Support Vector Machine
- K-Nearest Neighbors
- Extra Trees Classifier

The best model was selected using validation macro F1 score.

## Model Performance

| Model | Validation Accuracy | Macro F1 Score |
|---|---:|---:|
| **Extra Trees** | **74.32%** | **74.54%** |
| Random Forest | 72.97% | 73.62% |
| SVM | 72.30% | 72.53% |
| KNN | 65.54% | 63.25% |

### Final Selected Model

- Algorithm: Extra Trees Classifier
- Number of trees: 500
- Input features: 288
- Supported classes: 26
- Preliminary test accuracy: 71.57%
- Compressed model size: 14.76 MiB
- Model size reduction: 84.05%

### Live Testing

The updated application successfully recognized eight selected mudras during informal webcam testing, including Pataka, Shikhara, Mayura, Mushti and Tripataka.

These observations demonstrate prototype functionality but do not establish general real-world accuracy.

## Supported Mudras

| | | |
|---|---|---|
| Hamsapaksha | Arala | Ardhachandra |
| Ardhapataka | Bhramara | Chandrakala |
| Chatura | Hamsasya | Kangula |
| Kapittha | Kartarimukha | Kataka |
| Mayura | Mrigashirsha | Mukula |
| Mushti | Padmakosha | Pataka |
| Sarpashirsha | Shikhara | Shukatunda |
| Simhamukha | Suchi | Tamrachuda |
| Tripataka | Trishula | |

## Project Structure

```text
MudraVision/
├── MudraVision_Final.ipynb
├── advanced_mudra_model.pkl
├── mudra_classes.pkl
├── advanced_model_comparison.csv
├── model_comparison.csv
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
```

## Getting Started

The current implementation is designed to run in Google Colab.

### Prerequisites

- A computer with a webcam.
- Google Colab access.
- Google Drive access.
- Required Python libraries.

### Quick Demonstration

1. Download `MudraVision_Final.ipynb` from this repository.
2. Download `advanced_mudra_model.pkl` and `mudra_classes.pkl`.
3. Create a folder named `MudraVision` inside Google Drive's My Drive.
4. Upload both model files into that folder.
5. Open the notebook in Google Colab.
6. Run Section 1 to initialize the environment and mount Google Drive.
7. Run Section 2 to initialize the shared functions and hand detector.
8. Run Section 8 to launch the live recognition application.
9. Allow browser camera access.
10. Click Start Recognition and perform a mudra.

The pretrained model allows demonstration without repeating the complete training pipeline.

For full model training, obtain the original dataset and execute the relevant dataset preparation, feature extraction and training sections.

Only load serialized model files from trusted sources.

## Applications

- AI-assisted classical dance education.
- Interactive mudra learning systems.
- Digital preservation of Indian classical dance.
- Gesture recognition research.
- Vision-based human-computer interaction.
- Educational computer vision demonstrations.

## Limitations

- Limited dataset size and independent recording diversity.
- Potential near-duplicate leakage across the original dataset splits.
- Only 25 classes represented in the final test split.
- Some complex mudras are difficult for MediaPipe to detect.
- Predictions may vary with lighting, camera angle and hand visibility.
- Confidence scores are not calibrated measures of correctness.
- Live testing was informal and involved a limited number of gestures and users.

The reported results should therefore be interpreted as preliminary prototype performance.

## Future Scope

- Recognition of double-hand mudras.
- Larger and more diverse training datasets.
- Recording-independent dataset evaluation.
- Finger-position correction and learning feedback.
- Interactive Kathak learning application.
- Mobile and web-based deployment.
- Dynamic gesture and dance sequence recognition.

## Motivation

MudraVision was developed to explore the intersection of Indian classical dance and artificial intelligence, demonstrating how computer vision can support traditional artistic knowledge through modern computational techniques.

## Author

**Sommya Gupta**

B.Tech Information Technology Student, NMIMS

Classical Kathak Dancer | Machine Learning and Computer Vision Enthusiast

[GitHub Profile](https://github.com/sommya-gupta)

## License and Attribution

The original project code is licensed under the MIT License.

The third-party dataset and pretrained MediaPipe assets remain subject to their respective licensing conditions. Dataset ownership and attribution belong to the original creators.

---

*Bridging classical Indian dance and artificial intelligence through computer vision.*
