import torch
import torch.nn as nn
import torch.nn.functional as F

# feature vector dimenstion 
__FEAT_DIM__ = 1024
# number of labels, default as 4
__CLS_DIM__ = 4

class Expert(nn.Module):
    """expert nn"""
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(Expert, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

class GatingNetwork(nn.Module):
    """gate nn"""
    def __init__(self, input_dim, num_experts):
        super(GatingNetwork, self).__init__()
        # output dim equals to the number of experts
        self.fc = nn.Linear(input_dim, num_experts) 

    def forward(self, x):
        # softmax to get weights
        return F.softmax(self.fc(x), dim=1)

class MoE(nn.Module):
    """mixture of experts"""
    def __init__(self, input_dim, hidden_dim, output_dim, num_experts):
        super(MoE, self).__init__()
        # initialize multiple experts
        self.experts = nn.ModuleList([
            Expert(input_dim, hidden_dim, output_dim) for _ in range(num_experts)
        ])
        # initialize gating network 
        self.gate = GatingNetwork(input_dim, num_experts)

    def forward(self, x):
        # 1. gating network to get weights for each expert
        gate_weights = self.gate(x)  # shape:(batch_size, num_experts)
        # 2. each expert process input, get output
        expert_outputs = [expert(x).unsqueeze(1) for expert in self.experts]  # each shape:(batch_size, 1, output_dim)
        expert_outputs = torch.cat(expert_outputs, dim=1)  # shape:(batch_size, num_experts, output_dim)
        
        # 3. weights multiply expert outputs and sum up (weighted average)
        gate_weights = gate_weights.unsqueeze(2)  # shape:(batch_size, num_experts, 1)
        moe_output = torch.sum(gate_weights * expert_outputs, dim=1)  # shape:(batch_size, output_dim)
        return moe_output
