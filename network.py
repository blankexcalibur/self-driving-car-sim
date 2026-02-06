import random

class NeuralNetwork:
    def __init__(self, neuron_counts):
        self.levels = []
        for i in range(len(neuron_counts) - 1):
            self.levels.append(Level(
                neuron_counts[i], neuron_counts[i+1]
            ))
    
    @staticmethod
    def mutate(network, amount=1):
        for level in network.levels:
            # Mutate Biases
            for i in range(len(level.biases)):
                level.biases[i] = level.biases[i] + (random.random() * 2 - 1) * amount
            
            # Mutate Weights
            for i in range(len(level.weights)):
                for j in range(len(level.weights[i])):
                    level.weights[i][j] = level.weights[i][j] + (random.random() * 2 - 1) * amount

    @staticmethod
    def feed_forward(given_inputs, network):
        # Pass inputs through the first level
        outputs = Level.feed_forward(given_inputs, network.levels[0])
        # Pass those outputs as inputs to the next level
        for i in range(1, len(network.levels)):
            outputs = Level.feed_forward(outputs, network.levels[i])
        return outputs

class Level:
    def __init__(self, input_count, output_count):
        self.inputs = [0] * input_count
        self.outputs = [0] * output_count
        self.biases = [0] * output_count
        self.weights = []

        # Create weight connections for every input-output pair
        for i in range(input_count):
            self.weights.append([0] * output_count)

        self._randomize()

    def _randomize(self):
        # Initialize with random values between -1 and 1
        for i in range(len(self.inputs)):
            for j in range(len(self.outputs)):
                self.weights[i][j] = random.random() * 2 - 1

        for i in range(len(self.biases)):
            self.biases[i] = random.random() * 2 - 1

    @staticmethod
    def feed_forward(given_inputs, level):
        level.inputs = given_inputs[:]

        for i in range(len(level.outputs)):
            sum_val = 0
            for j in range(len(level.inputs)):
                sum_val += level.inputs[j] * level.weights[j][i]

            # Binary activation: Does the neuron 'fire' (1) or stay silent (0)?
            if sum_val > level.biases[i]:
                level.outputs[i] = 1
            else:
                level.outputs[i] = 0

        return level.outputs
    