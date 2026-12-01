class Network:
    """Fake network: same interface as the real one, for UI development."""

    def __init__(self, nb_hidden):
        self.nb_hidden = nb_hidden
        self.error = 0.25

    def train(self, inputs, outputs, nb_rounds):
        self.error = self.error * 0.95
        return self.error

    def predict_grid(self, nb_rows, nb_columns):
        grid = []
        for row in range(nb_rows):
            row_values = []
            for column in range(nb_columns):
                row_values.append((column + 0.5) / nb_columns + 10*self.error)
            grid.append(row_values)
        return grid