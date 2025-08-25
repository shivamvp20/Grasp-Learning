from SRC.models.q1 import Q1Network
from SRC.models.q2 import Q2Network
import torch

def test_q1():
    model = Q1Network(in_channels=1, hidden_dim=32)
    dummy_input = torch.randn(2, 1, 64, 64)  
    output = model(dummy_input)
    print("Q1 output shape:", output.shape)  
def test_q2():
    model = Q2Network(in_channels=1, hidden_dim=32, num_orientations=16)
    dummy_input = torch.randn(2, 1, 32, 32)
    output = model(dummy_input)
    print("Q2 output shape:", output.shape) 

if __name__ == "__main__":
    test_q1()
    test_q2()