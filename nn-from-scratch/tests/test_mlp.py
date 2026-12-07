import numpy as np
from nn_from_scratch.mlp import OurNeuralNetwork, mse_loss


def test_mse_loss():
    y_true = np.array([1, 0, 0, 1])
    y_pred = np.array([0, 0, 0, 0])
    assert np.isclose(mse_loss(y_true, y_pred), 0.5)


def test_mlp_training_converges_and_predicts():
    data = np.array([
        [-2, -1],   # Alice (F)
        [25, 6],    # Bob (M)
        [17, 4],    # Charlie (M)
        [-15, -6],  # Diana (F)
    ])
    all_y_trues = np.array([1, 0, 0, 1])

    net = OurNeuralNetwork(seed=42)
    loss_history = net.train(data, all_y_trues, learn_rate=0.1, epochs=1000)

    # 验证 Loss 收敛
    assert loss_history[-1] < 0.01
    assert loss_history[-1] < loss_history[0]

    # 验证新样本预测
    emily = np.array([-7, -3])  # Female -> 接近 1
    frank = np.array([20, 2])   # Male -> 接近 0
    assert net.feedforward(emily) > 0.9
    assert net.feedforward(frank) < 0.1