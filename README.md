# EuroSAT Land Use Classification (PyTorch)

Classifies a satellite image patch into one of 10 land-use classes using a
fine-tuned ResNet18 (transfer learning).

## Results
- Test accuracy: 97.85% | Macro F1: 0.9780 (4,050 held-out images)
- Compared two configurations (validation accuracy):
  - A: frozen backbone, lr 1e-3 -> 90.22%
  - B: fine-tune all layers, lr 1e-4 -> 97.75% (best)
- Custom Google Maps screenshots: 3/5 correct (domain shift limitation)

## Dataset
EuroSAT RGB (27,000 images, 10 classes): https://github.com/phelber/EuroSAT
Downloaded automatically with `torchvision.datasets.EuroSAT(root="data", download=True)`.
Split: 70% train / 15% validation / 15% test (stratified, seed 42).

## Model
ResNet18 pretrained on ImageNet, with a new 10-class head.
Files: `models/resnet18_eurosat.pth` (weights) and `models/model_config.json`
(class names, image size, normalization).

## How to run
1. Open the notebook in Kaggle or Colab with a GPU (internet on).
2. Run all cells. The dataset downloads automatically.
3. The last cell tests custom images; upload your own and name them
   `<classname>_<anything>.png` (for example `forest_1.png`).

## Notebook
Kaggle link: (https://www.kaggle.com/code/samafadel/eurosat-land-use-classification)

## Team
[Sama Fadel Ahmed: 230145,
Nahla Abdelhakeem Ahmed: 230371,
Salma Amr Ezzat: 231143,
Esraa Mohamed Ibrahiem: 230049,
Aya Hussain : 231073,
]