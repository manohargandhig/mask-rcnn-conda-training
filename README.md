# Mask R-CNN Training for Object Detection and Instance Segmentation

## Overview

This repository presents a complete implementation of a Mask R-CNN-based pipeline for object detection and instance segmentation. The project is part of a larger robotic perception framework focused on enabling accurate scene understanding in cluttered environments.

The system leverages deep learning-based instance segmentation to identify and isolate objects at a pixel level, which is critical for downstream tasks such as 3D reconstruction and robotic manipulation.

---

## Key Features

* Instance segmentation using Mask R-CNN
* Pixel-level object detection in cluttered environments
* Custom dataset training
* Structured multi-stage training strategy
* Integration-ready for robotic perception pipelines

---

## Methodology

### Mask R-CNN for Instance Segmentation

Mask R-CNN is used as the core model for semantic instance segmentation. The architecture is based on a two-stage framework:

1. Region Proposal Network (RPN) for object detection
2. Pixel-wise mask prediction for each detected instance

The model is capable of:

* Detecting object classes
* Generating high-resolution segmentation masks
* Assigning confidence scores for each detection

This enables precise object boundary detection, which is essential for real-world robotic applications in cluttered environments .

---

## Dataset

A custom dataset was created specifically for this project to simulate real-world object interaction scenarios.

### Dataset Details

* Total Objects: 5

  * Scissor
  * Stapler
  * Calculator
  * Cube
  * Mouse

### Dataset Acquisition

* Images captured using **Intel RealSense D435i RGB-D camera**
* Ensures consistent RGB and depth data for training and testing

### Dataset Split

* Training: 220 images
* Validation: 20 images
* Testing: 10 images

### Data Characteristics

* Image resolution: **1024 × 1024**
* High-quality polygon annotations (not bounding boxes)
* Focus on accurate object boundaries

### Data Augmentation

* Horizontal flipping
* Brightness variation
* Rotation

These augmentations improved generalization while maintaining realistic data distribution .

---

## Training Strategy

A **multi-stage training approach** was adopted to improve convergence and model performance.

### Training Stages

| Stage   | Layers Trained     | Learning Rate | Epochs |
| ------- | ------------------ | ------------- | ------ |
| Stage 1 | Head layers        | 0.001         | 30     |
| Stage 2 | Deeper layers (4+) | 0.0001        | 30     |
| Stage 3 | All layers         | 0.00001       | 30     |

### Training Approach

* Initial training focuses on high-level features (head layers)
* Gradual fine-tuning of deeper layers
* Final full-network optimization

### Learning Rate Strategy

* Step-wise decay:

  * 0.001 → 0.0001 → 0.00001
* Ensures stable convergence and prevents overfitting

This staged training improves feature learning and allows the model to adapt effectively to a small dataset .

---

## Performance Metrics

The model demonstrated strong performance on the custom dataset:

* Mean Average Precision (mAP): **1.0**
* Pixel Accuracy: **0.9817**
* Intersection over Union (IoU):

  * Initial: 0.8407
  * Improved: 0.9042

---

## Results

* Accurate object detection in cluttered environments
* High-quality segmentation masks
* Reliable instance separation
* Stable training convergence

Real-time testing demonstrated:

* Detection confidence ~0.95
* Execution speed: **0.18 – 0.45 FPS**

---

## Installation

```bash id="install_cmd"
conda env create -f environment.yml
conda activate mask
```

---

## Usage

### Training

```bash id="train_cmd"
cd ~/Mask_RCNN-master/Mask_RCNN-master
python custom.py
```

### Testing / Inference

Use the provided notebooks or scripts for evaluation.

---

## Project Structure

```id="proj_struct"
Mask_RCNN-master/
├── mrcnn/
├── samples/
├── Dataset/
├── custom.py
├── utils.py
├── environment.yml
├── requirements.txt
├── README.md
```

---

## Applications

* Robotic bin picking
* Autonomous manipulation
* Scene understanding in cluttered environments
* Object-level perception systems

---

## Conclusion

This project demonstrates an effective implementation of Mask R-CNN for instance segmentation using a structured training approach and a custom dataset. The results validate the capability of deep learning-based perception systems in handling object detection tasks within complex environments.

---

## Authors

* Manohar Gandhi
* Aswin Kumar M S
* S Sai Sankalp

