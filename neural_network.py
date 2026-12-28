"""A fully connected neural network written with NumPy only.

Forward pass, backpropagation, L1/L2 penalties, inverted dropout, He
initialisation, and stochastic or mini-batch gradient descent.
"""
import math
from enum import Enum
from math import sqrt

import matplotlib.pyplot as plt
import numpy as np
from numpy.random import randn


class PredictionType(Enum):
    BINARY_CLASSIFICATION = 1
    MULTI_CLASSIFICATION = 2
    REGRESSION = 3


class OptimizerType(Enum):
    SGD = 1
    BATCH_SGD = 2  # full or mini-batch, depending on batch_size
    NONE = 3


class NeuralNetwork:
    def __init__(self, num_hidden_layers, num_neurons, hidden_layer_func, output_activ_func, dropout_rates, l1, l2,
                 epochs, batch_size, lr, X, y, X_val, y_val, X_test, y_test, prediction_type, optimizer_type):
        self.num_hidden_layers = num_hidden_layers # Number of hidden layers in network
        self.num_neurons = num_neurons # Number of neurons (units) in each hidden layer
        self.hidden_layer_func = hidden_layer_func # Activation function for the hidden layers
        self.output_activ_func = output_activ_func # Activation function for the output layer
        self.dropout_rates = dropout_rates # List of dropout rates (one for each layer in the network)
        self.consider_dropout = False # Used for applying mask in forward and backward propagation
        self.masks = [] # To store the calculated masks for inverted dropout, which is necessary for backpropagation
        self.l1 = l1 # l1 regularization
        self.l2 = l2 # l2 regularization
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr # learning rate
        self.X = X
        self.y = y # For CIFAR 10, each label will be a one-hot encoded array with 10 values [0 1 0 ... 0] for example
        self.W = [] # Weights
        self.b = [] # Biases
        self.A = [] # Activation functions
        self.Z = [] # Calculated output values
        self.losses = []
        self.prediction_type = prediction_type # To use when computing loss function
        self.optimizer_type = optimizer_type # To use when optimising
        self.mini_batch_indices = []
        self.dW = [] # Weight gradients for optimizer
        self.db = [] # Bias gradients for optimizer
        self.av_losses = [] # Average loss for each epoch in batch SGD
        self.av_val_losses = [] # Average loss for each epoch in batch SGD
        self.X_test = X_test  # For evaluating dataset on test set
        self.y_test = y_test
        self.X_val = X_val  # For evaluating dataset on validation set
        self.y_val = y_val

    @staticmethod
    def sigmoid(x):
        return 1 / (1 + np.e ** -x)

    @staticmethod
    # Derivative of sigmoid
    def d_sigmoid(x):
        return x * (1.0 - x)

    @staticmethod
    def relu(x):
        return np.maximum(0, x)

    @staticmethod
    # Derivative of ReLU
    def d_relu(x):
        return (x > 0).astype(float)

    @staticmethod
    def softmax(x):
        # Numerically stable softmax implementation (prevents large weight values)
        x = x - np.max(x, axis=1, keepdims=True)
        e = np.exp(x)
        return e / np.sum(e, axis=1, keepdims=True)

    @staticmethod
    # Derivative of softmax
    def d_softmax(y_hat, y):
        # y_hat is the activation function output for a specific layer in the neural network
        return (y_hat - y)

    @staticmethod
    def mse_loss_derivative(a,y):
        # The division by the batch size happens in backward_pass
        return 2 * (a - y) / a.shape[1]

    # Compute loss function for the neural network
    # Set default prediction type to multi classification as the CIFAR 10 dataset is being used
    def compute_loss(self, y, y_pred, lambda_l1=0.0, lambda_l2=0.0, classification_type=PredictionType.MULTI_CLASSIFICATION):
        m = len(y)
        W = self.W

        if (classification_type == PredictionType.REGRESSION):
            # Mean Squared Error Loss for regression
            base_loss = np.mean((y - y_pred) ** 2)
        elif (classification_type == PredictionType.BINARY_CLASSIFICATION):
            # Binary Cross-Entropy Loss for binary classification
            base_loss = np.mean(-y * np.log(y_pred + 1e-8) - (1-y)*np.log(1-y_pred + 1e-8))
        else:
            # Categorical Cross-Entropy for multi class classification
            # Adapted from GeeksForGeeks (2025)
            base_loss = -np.sum(y * np.log(y_pred + 1e-8)) / m


        # Calculate L1 loss sums and L2 loss sums
        l1_loss_sum = 0
        l2_loss_sum = 0

        for i in range(len(W)):
            l1_loss_sum += np.sum(np.abs(W[i]))
            l2_loss_sum += np.sum(W[i] ** 2)

        # L1 and L2 penalties, need to sum over all weights
        # Each weight will be a matrix, so sum over all elements in each matrix
        l1_loss = lambda_l1 * l1_loss_sum
        l2_loss = lambda_l2 * l2_loss_sum

        return base_loss + l1_loss + l2_loss

    def test_accuracy(self):
        y_test_hat = self.forward_pass(self.X_test, is_training=False)

        # Adapted from Soklaski (2021) classification accuracy
        pred_labels = np.argmax(y_test_hat, axis=1)
        true_labels = np.argmax(self.y_test, axis=1)
        test_accuracy = np.mean(pred_labels == true_labels)
        print("Test accuracy: ", test_accuracy)

    def plot_loss_curves(self, train_av_losses, val_av_losses):
        # Plot loss curve using average epoch losses
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(train_av_losses, label='Train')
        ax.plot(val_av_losses, label='Validation')
        ax.set_title("Training and Validation Loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Average Loss Across Batches")
        # For whole number epochs on the x-axis
        ax.set_xticks(list(range(self.epochs)))
        ax.legend()

    def update_sgd(self):
        learning_rate = self.lr

        for i in range(len(self.W)):
            self.W[i] = self.W[i] - learning_rate * self.dW[i]
            self.b[i] = self.b[i] - learning_rate * self.db[i]

            self.dW[i] = None
            self.db[i] = None
        return

    def initialise_network(self):
        # Initialise weight and bias lists
        W = []
        b = []

        # Initialise biases
        layer_dims = [self.X.shape[1]] + self.num_neurons + [self.y.shape[1]]
        for i in range(1, len(layer_dims)):
            curr_size = layer_dims[i]
            b_i = 2 * np.random.random((1, curr_size)) -1
            b.append(b_i)

        # Initialise weights
        # Dimension for first hidden layer is (number of neurons for 1st hidden layer x number of X inputs)
        # He Initialization for weight, Brownlee (2021)
        std = sqrt(2.0 / self.X.shape[1])
        w_0 = randn(*(self.num_neurons[0], self.X.shape[1])) * std # (3072, h1)
        W.append(w_0)

        # Dimension for remaining hidden layers is (number of neurons for current hidden layer x number of neurons for previous hidden layer)
        for i in range(1, len(self.num_neurons)):
            std = sqrt(2.0 / self.num_neurons[i-1])
            w_i = randn(*(self.num_neurons[i], self.num_neurons[i-1])) * std
            W.append(w_i)

        std = sqrt(2.0 / self.num_neurons[-1])
        w_out = randn(*(self.y.shape[1], self.num_neurons[-1])) * std
        W.append(w_out)

        self.W = W
        self.b = b


    def forward_pass(self, X=None, is_training=False):
        # Reset masks for forward propagation
        self.masks = []

        if X is None:
            X = self.X

        # z = a_prev @ w + b
        # Activation function mappings

        activ_fs = {"sigmoid": NeuralNetwork.sigmoid, "relu": NeuralNetwork.relu, "softmax": NeuralNetwork.softmax}

        A = [] # 2-D, one array for each layer of the network (activation function outputs)
        Z = [] # Outputs

        # First hidden layer
        # Dot product of X with current weight matrix
        z1 = np.dot(X, self.W[0].T) + self.b[0]
        a1 = activ_fs[self.hidden_layer_func](z1)

        # Inverted dropout before first hidden layer
        if self.consider_dropout and is_training:
            dropout_rate = (self.dropout_rates)[0]
            p = 1 - dropout_rate # Calculate the proportion to keep
            mask = (np.random.rand(*a1.shape) < p) / p # Scale by 1/p so the expected activation is unchanged
            a1 = a1 * mask
            self.masks.append(mask) # Update mask list

        A.append(a1)
        Z.append(z1)

        # Rest of the hidden layers
        for i in range(1, len(self.W) - 1): # Start at index 1 as we have updated the values for the 0th index
            # Dot product of previous activation matrix with current weight matrix
            z_i = np.dot(A[i-1], self.W[i].T) + self.b[i]
            a_i = activ_fs[self.hidden_layer_func](z_i)

            # Inverted dropout before remaining hidden layers
            if self.consider_dropout and is_training:
                dropout_rate = (self.dropout_rates)[i]
                p = 1 - dropout_rate # Calculate the proportion to keep
                mask = (np.random.rand(*a_i.shape) < p) / p
                a_i = a_i * mask
                self.masks.append(mask) # Update mask list

            Z.append(z_i)
            A.append(a_i)

        # Output layer
        z_out = np.dot(A[-1], self.W[-1].T) + self.b[-1]
        a_out = activ_fs[self.output_activ_func](z_out)
        Z.append(z_out)
        A.append(a_out)

        self.Z = Z
        self.A = A

        return a_out


    def backward_pass(self, X=None, y=None, is_training=False):
        if X is None:
            X = self.X
        if y is None:
            y = self.y

        # Map activation function to corresponding derivative calculation function
        activ_deriv = {"sigmoid": NeuralNetwork.d_sigmoid, "relu": NeuralNetwork.d_relu, "softmax": NeuralNetwork.d_softmax}

        delta_L_an = None
        backwards_loss = None
        delta_an_zn = None
        delta_zn_wn = None

        A = self.A
        W = self.W

        # For Stochastic Gradient Descent
        if (self.optimizer_type != OptimizerType.NONE):
            self.dW = [None] * len(W)
            self.db = [None] * len(W)

        num_hidden_layers = len(W) - 1
        m = len(y)

        for n in reversed(range(len(W))):
            an = A[n]

            # Calculate derivative of Loss with respect to the activation
            if (n==num_hidden_layers): # Output layer case
                if (self.output_activ_func == "relu"):
                    backwards_loss = NeuralNetwork.mse_loss_derivative(an, y) * self.d_relu(an)
                else: # Sigmoid and softmax cases
                    backwards_loss = (A[n] - y)
            else: # Hidden layers
                w_n1 = W[n+1]

                delta_L_an = backwards_loss.dot(w_n1)

                # Inverted dropout
                # Applied when multiplying weights with incoming backwards loss
                if self.consider_dropout and is_training:
                    # Extract mask for current hidden layer
                    # Masks list is from 0 to (n-1)
                    mask = self.masks[n]
                    delta_L_an *= mask

                # Assume softmax will not be used in hidden layers
                delta_an_zn = activ_deriv[self.hidden_layer_func](an)

                # Update the backwards loss (to be used for the next layer)
                backwards_loss = delta_L_an * delta_an_zn

            # Activation of the previous layer (the input itself for the first layer)
            delta_zn_wn = X if (n == 0) else A[n - 1]

            # Calculate the weight update
            weight_update = (backwards_loss.T @ delta_zn_wn) / m

            # L1 L2 Regularization
            if (self.l1 > 0):
                weight_update += (self.l1) * np.sign(self.W[n])
            if (self.l2 > 0):
                weight_update += 2 * (self.l2) * self.W[n]

            # Calculate the bias update
            bias_update = np.mean(backwards_loss, axis=0, keepdims=True)

            # SGD weight and bias update
            if (self.optimizer_type != OptimizerType.NONE):
                self.dW[n] = weight_update
                self.db[n] = bias_update

        return


    def train(self):
        if (self.optimizer_type == OptimizerType.NONE):
            self.train_network()
        elif (self.optimizer_type == OptimizerType.SGD):
            self.train_network_sgd()
        elif (self.optimizer_type == OptimizerType.BATCH_SGD):
            self.train_network_batch()
        return

    def train_network(self):
        # Determine whether neural network is set to apply inverted dropout
        self.consider_dropout = True if (len(self.dropout_rates) != 0) else False

        # Initialise the weights and biases of the neural network
        self.initialise_network()

        # Execute forward pass of the neural network
        y_hat = self.forward_pass(self.X, is_training=True)

        # Calculate the loss using the calculated predictions
        loss = self.compute_loss(self.y, y_hat, self.l1, self.l2, self.prediction_type)
        self.losses.append(loss)

        # Backpropagation for the neural network
        self.backward_pass(self.X, self.y, is_training=True)

    def run_network_sgd(self, X, y, num_data_points, indices, is_training, curr_epoch):
        PRINT_INTERVAL = 5000
        losses = []

        # For calculating final accuracy
        num_correct_predictions = 0

        # Execute forward and backward pass for each point in dataset
        for i in range(num_data_points):
            # Choose random item
            p = indices[i]
            curr_X_point = X[p]
            curr_y_point = y[p]

            # Introduce 1 in the shape to account for dimension matching in backpropagation
            curr_X_point = np.expand_dims(curr_X_point, axis=0)
            curr_y_point = np.expand_dims(curr_y_point, axis=0)

            # Execute forward pass of the neural network
            y_hat = self.forward_pass(curr_X_point, is_training=is_training)

            # For calculating final accuracy
            # Adapted from alercelik (2019) and Soklaski (2021) classification accuracy
            pred_labels = np.argmax(y_hat, axis=1) # Index of predictions (1) for current point
            true_labels = np.argmax(curr_y_point, axis=1)  # Index of label (1) for current point

            # Accumulate count
            # Number of instances where predicted class equals true class
            num_correct_predictions += (pred_labels == true_labels).sum() # 0 or 1

            # Calculate the loss using the calculated predictions
            loss = self.compute_loss(curr_y_point, y_hat, self.l1, self.l2, self.prediction_type)
            losses.append(loss)

            if is_training:
                # Backpropagation for the neural network
                self.backward_pass(curr_X_point, curr_y_point, is_training=True)

                # Stochastic gradient descent
                self.update_sgd()

            if (i + 1) % PRINT_INTERVAL == 0:
                last_epoch_index = self.epochs - 1
                print(f"Epoch {curr_epoch}/{last_epoch_index} | Iteration {i+1}/{num_data_points} | Last Loss: {loss:.6f}")

        # For calculating final accuracy
        final_accuracy = num_correct_predictions / len(X)

        val_train = "train" if (is_training) else "validation"
        print("Epoch: " + str(curr_epoch) + " " + val_train + " accuracy: " + str(final_accuracy))

        return losses

    def train_network_sgd(self):
        # Determine whether neural network is set to apply inverted dropout
        self.consider_dropout = True if (len(self.dropout_rates) != 0) else False

        # Initialise the weights and biases of the neural network
        self.initialise_network()

        # (Training) Generate random index for each point in the X dataset
        train_num_data_points = len(self.X)
        train_indices = np.random.permutation(train_num_data_points)

        # (Validation) Generate random index for each point in the X dataset
        val_num_data_points = len(self.X_val)
        val_indices = np.random.permutation(val_num_data_points)

        for epoch in range(self.epochs):
            train_losses = self.run_network_sgd(self.X, self.y, train_num_data_points, train_indices, True, epoch)
            val_losses = self.run_network_sgd(self.X_val, self.y_val, val_num_data_points, val_indices, False, epoch)

            epoch_train_av_loss = sum(train_losses) / len(train_losses)
            epoch_val_av_loss = sum(val_losses) / len(val_losses)

            self.av_losses.append(epoch_train_av_loss)
            self.av_val_losses.append(epoch_val_av_loss)

            print("Average train epoch loss: ", epoch_train_av_loss)
            print("Average val epoch loss: ", epoch_val_av_loss)

            print(f"Epoch {epoch} finished.")

        self.test_accuracy()
        self.plot_loss_curves(self.av_losses, self.av_val_losses)

    def run_network_batch(self, X, y, m, num_batches, is_training, curr_epoch):
        losses = []
        batch_size = self.batch_size

        # Generate a random order of indices for the samples in X and y
        # Use to shuffle both X and y for consistency
        permutation = np.random.permutation(m)
        X_shuffled = X[permutation]
        y_shuffled = y[permutation]
        # For calculating final accuracy
        num_correct_predictions = 0

        for i in range(num_batches):
            # Get start and end indices for current batch
            start = i * batch_size
            end = min(start + batch_size, m)

            # Create the X and y batches using the indices
            X_batch = X_shuffled[start:end]
            y_batch = y_shuffled[start:end]

            # Execute forward pass of the neural network
            y_hat = self.forward_pass(X_batch, is_training=is_training)

            # For calculating final accuracy
            # Adapted from alercelik (2019) and Soklaski (2021) classification accuracy
            pred_labels = np.argmax(y_hat, axis=1) # Indices of predictions (1s) for current batch
            true_labels = np.argmax(y_batch, axis=1) # Indices of labels (1s) for current batch

            # Accumulate count
            # Number of instances where predicted class equals true class
            num_correct_predictions += (pred_labels == true_labels).sum()

            # Calculate the loss using the calculated predictions
            # Use shuffled y dataset for consistent indexing (as the indices have been randomised)
            loss = self.compute_loss(y_batch, y_hat, self.l1, self.l2, self.prediction_type)
            losses.append(loss)

            if is_training:
                # Backpropagation for the neural network
                self.backward_pass(X_batch, y_batch, is_training=True)

                # Stochastic gradient descent
                self.update_sgd()

        # For calculating final accuracy
        final_accuracy = num_correct_predictions / len(X)

        val_train = "train" if (is_training) else "validation"
        print("Epoch: " + str(curr_epoch) + " " + val_train + " accuracy: " + str(final_accuracy))

        return losses


    # Also accounts for mini-batch SGD (by using a smaller batch size)
    def train_network_batch(self):
        print("Running mini batch...")
        # Determine whether neural network is set to apply inverted dropout
        self.consider_dropout = True if (len(self.dropout_rates) != 0) else False

        # Initialise the weights and biases of the neural network
        self.initialise_network()

        # (Training) Calculate the number of batches
        train_m = self.X.shape[0]
        batch_size = self.batch_size
        num_train_batches = math.ceil(train_m / batch_size) # Ceiling ensures the batch size is a whole number

        # (Validation) Calculate the number of batches
        val_m = self.X_val.shape[0]
        num_val_batches = math.ceil(val_m / batch_size)

        for epoch in range(self.epochs):
            train_losses = self.run_network_batch(self.X, self.y, train_m, num_train_batches, True, epoch)
            val_losses = self.run_network_batch(self.X_val, self.y_val, val_m, num_val_batches, False, epoch)

            epoch_train_av_loss = sum(train_losses) / len(train_losses)
            epoch_val_av_loss = sum(val_losses) / len(val_losses)

            self.av_losses.append(epoch_train_av_loss)
            self.av_val_losses.append(epoch_val_av_loss)

            print("Average train epoch loss: ", epoch_train_av_loss)
            print("Average val epoch loss: ", epoch_val_av_loss)

            print(f"Epoch {epoch} finished.")

        self.test_accuracy()
        self.plot_loss_curves(self.av_losses, self.av_val_losses)
