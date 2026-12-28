# Neural networks for image classification

Two tasks, from the ground up. First a neural network written in NumPy, with backpropagation by hand. Then PyTorch models that tell 15 kinds of sports ball apart, and a look at why the first one failed on new photos.

Team project for the Programming and Mathematics for Artificial Intelligence module of my MSc in Artificial Intelligence at City St George's, University of London.

![Accuracy of the three sports-ball models on training photos and on new photos](docs/figures/overfitting.png)

## Sports balls in PyTorch

**A CNN trained from scratch memorised the photos.** It named 99% of its training images correctly and 45% of new ones. Validation loss was already rising after the third epoch.

**Regularisation closed part of the gap but barely helped.** Dropout, an L2 penalty and augmentation cut training accuracy to 83% and lifted test accuracy to 49%.

**Transfer learning did help.** A frozen ResNet-18 with a small new classifier reached 76% on new photos, about the same as on its training photos.

## A neural network in NumPy

[`neural_network.py`](neural_network.py) contains the whole thing: forward pass, backpropagation, He initialisation, L1 and L2 penalties, inverted dropout, and stochastic or mini-batch gradient descent. The tests compare every gradient with a numerical estimate.

| CIFAR-10, 10 epochs | Test accuracy |
|---|---|
| 1 hidden layer of 256, one image at a time | 44.7% |
| 3 hidden layers of 512, mini-batches, 20% dropout | 48.3% |
| The same with L2 at 0.1 or 0.5, or L1 at 0.05 | 10.0% |

Guessing gives 10%. The network sees each image as a flat list of numbers and has no notion of neighbouring pixels, which limits how far it can go. About three quarters of its mistakes stay within a type: animals for animals, vehicles for vehicles.

### Fixed after submission

Writing the gradient tests turned up mistakes in the coursework version of the class:

- The bias update was divided by the batch size twice, so biases learned too slowly in mini-batch training.
- The two arguments of the loss function were swapped, so the reported loss was not cross-entropy. Training was not affected, because the gradient does not use that value.
- Dropout was not rescaled in the backward pass, and the regression gradient had the wrong sign.

All are corrected here. The accuracies above come from the original run, before the fix.

## Repository layout

```
neural_network.py   The NumPy network
notebooks/          01 CIFAR-10, 02 CNN, 03 regularised CNN, 04 transfer learning
results/            The accuracies above as CSV
scripts/            The chart above
tests/              Gradient checks, and a small end-to-end run on handwritten digits
```

## Running it

```bash
pip install -r requirements.txt
pytest
jupyter lab notebooks/
```

Notebook 01 downloads CIFAR-10. For the others, get the [sports balls dataset](https://www.kaggle.com/datasets/samuelcortinhas/sports-balls-multiclass-image-classification) from Kaggle and place its `train` and `test` folders in `data/Sports_Balls_Image_Dataset/`.

## Limitations

- Each model was trained once, with one random seed.
- The CIFAR-10 networks were still improving when training stopped at 10 epochs.
- In notebook 03 the validation images are augmented too, because they are split off after the transforms are set. Its validation loss is slightly pessimistic.
- The ResNet's training accuracy is the running value from its last epoch, not a separate pass over the training set as for the other two.

## Credits

The PyTorch notebooks are adapted from the official tutorials [Training a Classifier](https://docs.pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html) and [Transfer Learning for Computer Vision](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html). Other sources are listed in each notebook.
