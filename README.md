# Bird Species Classification

An image classifier that recognises 525 bird species, using transfer learning from a ResNet101 pretrained on ImageNet. It gets **86.8% accuracy on 2,625 test images**.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gautamp45/Bird-Species-Classification/blob/main/Birds_Classification.ipynb)

![Twelve random test images with predicted and true species; eleven are correct](images/predictions.png)

*Twelve random test images. The one mistake, in red, is a cinnamon teal labelled as a canvasback, another reddish-headed duck.*

## Results

| Split | Images | Accuracy |
|---|---|---|
| Training | 84,635 | 98.5% |
| Validation | 2,625 | 85.1% |
| Test | 2,625 | 86.8% |

Macro F1 on the test set is 0.87. There are only 5 test images per species, so scores for a single species are rough.

![Accuracy and loss over three epochs](images/training.png)

The gap between training and validation shows overfitting. Training stops as soon as training accuracy passes 97%, which happened after three epochs; validation loss had already stopped improving after the second.

## How it works

- **Input:** 224 × 224 colour images with pixel values scaled to 0-1
- **Base:** ResNet101 with ImageNet weights, mostly frozen
- **Head:** two dense layers (1024 and 512 units) and a 525-way softmax
- **Training:** RMSprop with a learning rate of 2e-5, batch size 32

## Run it

Open the notebook in Colab with a GPU runtime. Each epoch took about 9 minutes in the saved run.

The notebook downloads `gpiosenka/100-bird-species` from Kaggle with your own `kaggle.json` key. **That dataset page was no longer available when I checked in December 2026**, so you will need another copy with `train`, `valid` and `test` folders. All results are saved in the notebook.

## What I would do next

1. Add data augmentation and dropout to reduce overfitting.
2. Use ResNet's own input preprocessing instead of scaling to 0-1.
3. Fine-tune the last layers of the base. The notebook unfreezes the first 12, which hold general features and gain least from it.
4. Stop training on validation loss rather than training accuracy.
