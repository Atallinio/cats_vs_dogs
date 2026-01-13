# Cats vs Dogs Classification

A lightweight deep learning project for binary image classification using custom CNN architectures with depthwise separable convolutions. This project explores neural architecture search (NAS) with Optuna to find optimal model configurations while maintaining low parameter counts.

## Overview

This project implements efficient convolutional neural networks for classifying cats and dogs images from the TensorFlow Datasets `cats_vs_dogs` dataset. The focus is on building compact models (~82K-300K parameters) that achieve high validation accuracy (>92%) using depthwise separable convolutions.

## Features

- **Custom CNN Architectures**: Two lightweight models with varying complexity
- **Neural Architecture Search**: Automated hyperparameter tuning using Optuna
- **Data Augmentation Pipeline**: Multiple augmentation strategies including contrast adjustment
- **Custom Training Callbacks**: Dynamic checkpointing and validation accuracy jump detection
- **Model Fine-tuning**: Layer freezing and architecture modification techniques
- **GPU Memory Management**: Automatic GPU memory growth configuration

## Dataset

The project uses the TensorFlow Datasets `cats_vs_dogs` dataset, which contains 23,262 images .

**Data Split**:
- Training: 60% of dataset (with augmentation)
- Validation: 40% of dataset

## Data Preprocessing

Images undergo the following preprocessing pipeline :

1. Resize to 256x256 pixels
2. Normalize to [0, 1] range
3. Convert RGB to grayscale
4. Data augmentation:
   - Random horizontal/vertical flips
   - Random contrast adjustment (0.6-1.4)

The training set is augmented by concatenating original images with contrast-enhanced versions, effectively doubling the training data.

## Model Architectures

### Architecture 1: ~300K Parameters

A deeper model with 6 depthwise separable blocks :
- Input: 256x256x3 (RGB)
- 2 blocks: 64 filters, kernel 3x3, dilation 2
- 4 blocks: 256 filters, kernel 5x5
- Global Average Pooling
- Sigmoid output
- **Best validation accuracy: 91%+**

### Architecture 2: ~82K Parameters (Best Performance)

An optimized lightweight model discovered through NAS :
- Input: 256x256x1 (Grayscale)
- 10 depthwise separable blocks with varying configurations
- Filters: [16, 16, 32, 32, 128, 128, 128, 128, 32, 32]
- Kernel sizes: [3, 3, 3, 3, 5, 5, 5, 5, 7, 7]
- Dilation rates: [3, 1, 2, 1, 1, 1, 1, 1, 1, 1]
- Global Average Pooling
- Sigmoid output
- **Best validation accuracy: 92%+**

## Training Configuration

**Optimizer**: Adam with exponential learning rate decay 
- Initial learning rate: 0.001
- Decay steps: 10,000
- Decay rate: 0.9

**Loss Function**: Binary crossentropy

**Batch Size**: 32

**Custom Callbacks**:
- `DynamicCheckpoint`: Saves models only when validation accuracy exceeds threshold (0.92+)
- `ValAccJumpStop`: Early stopping when validation accuracy changes drastically (>10%)
- TensorBoard logging

## Neural Architecture Search

The project uses Optuna for automated hyperparameter optimization :

**Search Space**:
- Filter counts: [16, 32, 64, 128]
- Kernel sizes: [3, 5, 7]
- Dilation rates: [2, 3]
- Strides: [1, 2]

**Trials**: 50-100 iterations optimizing for maximum validation accuracy

