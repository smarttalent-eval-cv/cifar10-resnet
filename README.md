# CIFAR-10 image classifier in PyTorch

A small computer vision project that trains a ResNet-18 on the CIFAR-10 dataset with PyTorch and torchvision.

## What it does

- Loads CIFAR-10 with torchvision, with random crop and horizontal flip augmentation.
- Adapts ResNet-18 to 32x32 images by replacing the first convolution and removing the max pool.
- Trains with SGD, momentum and a cosine learning rate schedule, and reports test accuracy after each epoch.
- Saves the best model weights to `resnet18_cifar10.pt`.

## Run it

```
pip install -r requirements.txt
python train.py --epochs 30 --batch-size 128
```

Training runs on a GPU when one is available and falls back to the CPU otherwise.

This repository is a test fixture for Smart-Talent's evidence checks.
