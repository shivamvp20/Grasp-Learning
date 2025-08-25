import torch
import torch.nn as nn
import torch.nn.functional as F

class Q1Network(nn.Module):
    def __init__(self, in_channels=1, hidden_dim=32):
        
        super(Q1Network, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, hidden_dim, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(hidden_dim, 1, kernel_size=1, padding=0)  

    def forward(self, x):
        out = F.relu(self.conv1(x))
        out = F.relu(self.conv2(out))
        out = self.conv3(out)
        q_map = torch.sigmoid(out)
        return q_map