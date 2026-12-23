# DATA

## Dataset: CIFAR-10
- Source: https://www.cs.toronto.edu/~kriz/cifar.html (downloaded via torchvision `CIFAR10(download=True)`)
- Content: 60,000 32x32 RGB images, 10 classes (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck).
  Official split: 50,000 train / 10,000 test.
- Credit: Alex Krizhevsky, "Learning Multiple Layers of Features from Tiny Images", 2009. The dataset page asks users to cite this report.
- Terms: the dataset page does not state a formal license; use is for learning/research and creators are credited. Review the page before any redistribution.
- Raw images are NOT committed to this repository (see .gitignore). Re-download with the project scripts.
- Privacy: no personal data is used.

## Pretrained weights (Phase 4)
- torchvision MobileNetV3-small ImageNet weights, downloaded at runtime and not committed.
- Pretraining data (ImageNet) is an extra information source; possible class overlap with CIFAR-10 is disclosed in MODEL_CARD.md.
