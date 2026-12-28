import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest

sys.path.append(str(Path(__file__).resolve().parents[1]))
from neural_network import NeuralNetwork, OptimizerType, PredictionType


def build(X, y, **changes):
    settings = dict(num_hidden_layers=2, num_neurons=[7, 6], hidden_layer_func="relu",
                    output_activ_func="softmax", dropout_rates=[0, 0], l1=0, l2=0, epochs=1,
                    batch_size=16, lr=0.1, X=X, y=y, X_val=X, y_val=y, X_test=X, y_test=y,
                    prediction_type=PredictionType.MULTI_CLASSIFICATION,
                    optimizer_type=OptimizerType.BATCH_SGD)
    settings.update(changes)
    net = NeuralNetwork(**settings)
    net.consider_dropout = True
    net.initialise_network()
    return net


# The loss adds 1e-8 inside the logarithm, so the two gradients differ slightly.
TOLERANCE = 2e-4


def largest_gradient_error(net, X, y, seed=1, step=1e-5):
    """Compare backpropagation with a finite-difference estimate for every weight and bias."""
    def loss():
        np.random.seed(seed)                          # same dropout mask every time
        return net.compute_loss(y, net.forward_pass(X, is_training=True), net.l1, net.l2,
                                net.prediction_type)

    loss()
    net.backward_pass(X, y, is_training=True)
    worst = 0
    for params, grads in ((net.W, net.dW), (net.b, net.db)):
        for param, grad in zip(params, [g.copy() for g in grads]):
            for i in np.ndindex(param.shape):
                original = param[i]
                param[i] = original + step
                up = loss()
                param[i] = original - step
                down = loss()
                param[i] = original
                worst = max(worst, abs((up - down) / (2 * step) - grad[i]))
    return worst


@pytest.fixture
def data():
    np.random.seed(0)
    return np.random.randn(16, 5), np.eye(4)[np.random.randint(0, 4, 16)]


@pytest.mark.parametrize("changes", [
    {}, {"l1": 0.01}, {"l2": 0.01}, {"hidden_layer_func": "sigmoid"}, {"dropout_rates": [0.3, 0.2]},
], ids=["plain", "l1", "l2", "sigmoid", "dropout"])
def test_backpropagation_matches_numerical_gradient(data, changes):
    X, y = data
    assert largest_gradient_error(build(X, y, **changes), X, y) < TOLERANCE


def test_regression_gradient(data):
    X, _ = data
    y = np.abs(X[:, :1]) + 1
    net = build(X, y, output_activ_func="relu", prediction_type=PredictionType.REGRESSION)
    net.b[-1] += 3                                    # keep the output unit active
    assert largest_gradient_error(net, X, y) < TOLERANCE


def test_learns_handwritten_digits(capsys):
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split

    digits = load_digits()
    X_train, X_test, y_train, y_test = train_test_split(
        digits.data / 16, np.eye(10)[digits.target], test_size=0.25, random_state=42)
    np.random.seed(42)
    net = build(X_train, y_train, num_hidden_layers=1, num_neurons=[64], dropout_rates=[0], epochs=20,
                X_val=X_test, y_val=y_test, X_test=X_test, y_test=y_test)
    net.train()
    accuracy = float(capsys.readouterr().out.split("Test accuracy:")[1])
    assert accuracy > 0.95
    assert net.av_losses[-1] < 0.2 * net.av_losses[0]
