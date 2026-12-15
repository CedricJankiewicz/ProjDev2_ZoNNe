"""
File name: network.py
Author: Jason Roger Marc Edmonds
Created: 07.12.26
Last modified: 07.12.26
Version: 1.0

Neural network with one hidden layer, trained to classify points into two colours (0 = blue, 1 = red).

How it works:
    - each hidden neuron receives the point [x, y] and answers a number between 0 and 1 (its own straight line);
    - the output neuron receives the answers of the hidden neurons and gives the final answer.
    Training measures the derivative of the error for every weight and bias of every neuron
    (shift it a little, measure the error, put it back), then corrects them all at once.

Usage from the UI:
    from engine.network import Network

    network = Network(nb_hidden)                        # new network, random weights
    error = network.train(inputs, outputs, nb_rounds)   # a few training rounds, returns the current error
    grid = network.predict_grid(nb_rows, nb_columns)    # answer for every cell of the area

    inputs  : list of points [[x, y], ...], x and y between 0 and 1 (y = 0 at the bottom)
    outputs : colour of each point, 0 = blue, 1 = red
    grid    : grid[row][column], one number between 0 and 1 per cell, grid[0][0] = top left cell
              below 0.5 = blue, above 0.5 = red

    The network keeps its weights between two calls of train: calling it again continues the training.
    Measuring every derivative one by one is slow with many neurons and points: keep nb_rounds small (5 to 20).
"""
# ----------------------------------------------------------------------------------------------------------------------

import random
import math

# shift used to measure the derivatives, and size of the corrections at each round
STEP = 0.0001
LEARNING_RATE = 5

# number of values in a point (x and y)
NB_INPUTS = 2

# ----------------------------------------------------------------------------------------------------------------------


def sigmoid(nb):
    """
    Squeezes any number between 0 and 1: very negative -> close to 0, 0 -> 0.5, very positive -> close to 1.
    :param nb: number to transform
    :return: 1 / (1 + e^(-nb))
    """
    # math.exp overflows for very large values: the answer is already 0 there
    if nb < -500:
        return 0.0
    return 1 / (1 + math.exp(-nb))


# ----------------------------------------------------------------------------------------------------------------------


class Neuron:
    """
    One neuron: its weights (one per value received), its bias, and its answer for given values.
    """

    def __init__(self, nb_inputs):
        """
        Creates a neuron with weights and a bias drawn at random between -1 and 1.
        :param nb_inputs: number of values the neuron receives (2 for a point, or the number of hidden neurons
                          for the output neuron)
        """
        self.weights = []
        for index in range(nb_inputs):
            self.weights.append(random.uniform(-1, 1))
        self.bias = random.uniform(-1, 1)

    def predict(self, values):
        """
        Answer of the neuron for the values received.
        :param values: list of values (a point, or the answers of the hidden neurons)
        :return: number between 0 and 1
        """
        # weighted sum of the values, plus the bias
        result = 0
        for index in range(len(self.weights)):
            result += values[index] * self.weights[index]
        result += self.bias

        return sigmoid(result)


# ----------------------------------------------------------------------------------------------------------------------


class Network:
    """
    Hidden neurons + one output neuron. The answers of the hidden neurons are the inputs of the output neuron.
    """

    def __init__(self, nb_hidden, learning_rate):
        """
        Creates a new network with random weights and biases.
        :param nb_hidden: number of hidden neurons
        """
        # each hidden neuron receives a point
        self.hidden_neurons = []
        self.learning_rate = learning_rate
        for index in range(nb_hidden):
            self.hidden_neurons.append(Neuron(NB_INPUTS))

        # the output neuron receives one answer per hidden neuron
        self.output_neuron = Neuron(nb_hidden)

    def all_neurons(self):
        """
        :return: list of every neuron, hidden ones first, output neuron last
        """
        neurons = []
        for index in range(len(self.hidden_neurons)):
            neurons.append(self.hidden_neurons[index])
        neurons.append(self.output_neuron)
        return neurons

    def predict(self, point):
        """
        Answer of the whole network for one point.
        :param point: [x, y], between 0 and 1
        :return: number between 0 and 1 (close to 0 = blue, close to 1 = red)
        """
        # each hidden neuron looks at the point and gives its answer
        hidden_answers = []
        for index in range(len(self.hidden_neurons)):
            hidden_answers.append(self.hidden_neurons[index].predict(point))

        # the output neuron looks at these answers and gives the final answer
        return self.output_neuron.predict(hidden_answers)

    def compute_error(self, inputs, outputs):
        """
        Mean squared error of the network over all the points (the cost function).
        :param inputs: list of points
        :param outputs: expected colour of each point
        :return: mean error, 0 = perfect
        """
        total_error = 0
        for index in range(len(inputs)):
            gap = self.predict(inputs[index]) - outputs[index]
            total_error += gap * gap
        return total_error / len(inputs)

    def compute_derivatives(self, inputs, outputs):
        """
        Measures the derivative of the error for every weight and bias of every neuron.
        Each setting is shifted, the error measured, then the setting is put back: the network is unchanged.
        :param inputs: list of points
        :param outputs: expected colour of each point
        :return: the current error,
                 the weight derivatives, one sub-list per neuron (hidden ones first, output neuron last),
                 the bias derivatives, one number per neuron (same order)
        """
        base_error = self.compute_error(inputs, outputs)
        weight_derivatives = []
        bias_derivatives = []

        neurons = self.all_neurons()
        for neuron_index in range(len(neurons)):
            neuron = neurons[neuron_index]

            # one sub-list for the weight derivatives of this neuron
            weight_derivatives.append([])
            for weight_index in range(len(neuron.weights)):
                # shift a single weight, measure the error, then put the original value back
                original_value = neuron.weights[weight_index]
                neuron.weights[weight_index] = original_value - STEP
                reduced_error = self.compute_error(inputs, outputs)
                neuron.weights[weight_index] = original_value

                # base - reduced because we shifted downwards: gives the slope in the right direction
                weight_derivatives[neuron_index].append((base_error - reduced_error) / STEP)

            # same measurement for the bias of this neuron
            original_value = neuron.bias
            neuron.bias = original_value - STEP
            reduced_error = self.compute_error(inputs, outputs)
            neuron.bias = original_value
            bias_derivatives.append((base_error - reduced_error) / STEP)

        return base_error, weight_derivatives, bias_derivatives

    def train(self, inputs, outputs, nb_rounds):
        """
        Trains the network for a few rounds, starting from its current weights and biases.
        :param inputs: list of points [[x, y], ...], between 0 and 1
        :param outputs: colour of each point, 0 = blue, 1 = red
        :param nb_rounds: number of training rounds
        :return: the error of the network after these rounds (0.0 if there is no point)
        """
        # nothing to learn without points
        if len(inputs) == 0:
            return 0.0

        neurons = self.all_neurons()
        for round_number in range(nb_rounds):
            # 1. measure every derivative on the same state of the network
            base_error, weight_derivatives, bias_derivatives = self.compute_derivatives(inputs, outputs)

            # 2. correct every weight and bias of every neuron
            for neuron_index in range(len(neurons)):
                neuron = neurons[neuron_index]
                for weight_index in range(len(neuron.weights)):
                    neuron.weights[weight_index] -= self.learning_rate * weight_derivatives[neuron_index][weight_index]
                neuron.bias -= self.learning_rate * bias_derivatives[neuron_index]

        return self.compute_error(inputs, outputs)

    def predict_grid(self, nb_rows, nb_columns):
        """
        Answer of the network for the centre of every cell of a grid covering the whole area.
        :param nb_rows: number of rows of the grid
        :param nb_columns: number of columns of the grid
        :return: grid[row][column], numbers between 0 and 1, grid[0][0] = top left cell
        """
        grid = []
        for row in range(nb_rows):
            row_values = []
            for column in range(nb_columns):
                # centre of the cell, between 0 and 1 (row 0 is at the top, but y = 0 is at the bottom)
                x = (column + 0.5) / nb_columns
                y = 1 - (row + 0.5) / nb_rows
                row_values.append(self.predict([x, y]))
            grid.append(row_values)
        return grid


# ----------------------------------------------------------------------------------------------------------------------

# quick test, only runs when this file is launched directly (not when the UI imports it)
if __name__ == "__main__":
    # XOR: [0, 0] and [1, 1] are blue, [0, 1] and [1, 0] are red
    inputs = [[0, 0], [0, 1], [1, 0], [1, 1]]
    outputs = [0, 1, 1, 0]

    network = Network(2, 5)
    for step in range(20):
        error = network.train(inputs, outputs, 100)
        print("rounds:", (step + 1) * 100, " error:", round(error, 4))

    for index in range(len(inputs)):
        print(inputs[index], "->", round(network.predict(inputs[index]), 3), "| expected:", outputs[index])