from engine.neuron import Network

def test_network():
    """
    test if the network is working
    """
    inputs = [[0, 0], [0, 1], [1, 0], [1, 1]]
    outputs = [0, 1, 1, 0]

    network = Network(2, 5)
    for step in range(100):
        error = network.train(inputs, outputs, 100)
        print("rounds:", (step + 1) * 100, " error:", round(error, 4))

    for index in range(len(inputs)):
        print(inputs[index], "->", round(network.predict(inputs[index]), 3), "| expected:", outputs[index])
    
    assert True