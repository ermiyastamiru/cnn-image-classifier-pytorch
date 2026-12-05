# CNN Image Classifier (PyTorch)

A compact **ResNet-style convolutional network** trained from scratch on **CIFAR-10** (60k 32x32 images, 10 classes).

## Highlights
- Residual blocks with batch norm and 1x1 projection shortcuts
- Data augmentation: random crop with padding + horizontal flip
- SGD with Nesterov momentum, weight decay and a **one-cycle learning-rate schedule**
- Label smoothing (0.1) and dropout before the classifier
- Saves the best checkpoint by test accuracy

With this setup, a run of about 20 epochs on a single GPU typically reaches roughly 90%+ test accuracy (your result will depend on hardware and seed).

## Run
```bash
pip install -r requirements.txt
python train.py --epochs 20
```
CIFAR-10 downloads automatically into ./data.

## Files
| File | Purpose |
|---|---|
| model.py | SmallResNet architecture |
| train.py | data pipeline, training loop, evaluation |

## Roadmap
- [ ] Mixed precision (torch.autocast) for faster training
- [ ] Grad-CAM visualizations
- [ ] Transfer learning on a custom image dataset
