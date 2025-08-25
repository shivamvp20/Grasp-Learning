import torch
import torch.nn as nn
import torch.nn.functional as F

class Q2Network(nn.Module):
    def __init__(self, in_channels=1, hidden_dim=32, patch_size=32, pool_output_size=8, num_orientations=16):
    
        super(Q2Network, self).__init__()
        self.patch_size = patch_size
        self.pool_output_size = pool_output_size
        self.conv1 = nn.Conv2d(in_channels, hidden_dim, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.flattened_size = hidden_dim * (pool_output_size ** 2)
        self.fc1 = nn.Linear(self.flattened_size, 64)
        self.fc2 = nn.Linear(64, num_orientations)

    def forward(self, patch):

        out = F.relu(self.conv1(patch))
        out = F.relu(self.conv2(out))
        out = F.adaptive_avg_pool2d(out, (self.pool_output_size, self.pool_output_size))
        out = out.view(out.shape[0], -1) 
        out = F.relu(self.fc1(out))
        out = torch.sigmoid(self.fc2(out))  
        return out