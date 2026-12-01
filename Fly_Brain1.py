import os
import neuprint as npx
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# Connect
client = npx.Client(
    "neuprint.janelia.org",
    dataset="hemibrain:v1.2.1",
    token=os.environ["NEUPRINT_APPLICATION_CREDENTIALS"],
)

# Query mushroom body output neurons (MBONs)
neurons, roi_counts = npx.fetch_neurons(npx.NeuronCriteria(type="MBON.*", regex=True))
print(f"Found {len(neurons)} mushroom body neurons")

# Get connectivity
neuron_df, connections = npx.fetch_adjacencies(neurons.bodyId.values, neurons.bodyId.values)
print(f"Connectivity table shape: {connections.shape}")

# Build adjacency matrix
unique_neurons = np.unique(np.concatenate([connections.bodyId_pre.values, connections.bodyId_post.values]))
neuron_to_idx = {nid: i for i, nid in enumerate(unique_neurons)}

n = len(unique_neurons)
adjacency_matrix = np.zeros((n, n))

for _, row in connections.iterrows():
    i = neuron_to_idx[row.bodyId_pre]
    j = neuron_to_idx[row.bodyId_post]
    adjacency_matrix[i, j] = row.weight

print(f"Adjacency matrix shape: {adjacency_matrix.shape}")

# NOW the PyTorch code
adj_normalized = adjacency_matrix / (adjacency_matrix.max() + 1e-8)

class ConstrainedLayer(nn.Module):
    def __init__(self, adjacency_matrix):
        super().__init__()
        self.adj = torch.tensor(adjacency_matrix, dtype=torch.float32)
        self.weight = nn.Parameter(torch.ones_like(self.adj))

    def forward(self, x):
        masked_weight = self.weight * (self.adj > 0).float()
        return torch.matmul(x, masked_weight.t())

layer = ConstrainedLayer(adj_normalized)
test_input = torch.randn(1, n)
output = layer(test_input)
print(f"Input shape: {test_input.shape}, Output shape: {output.shape}")

import torch.nn.functional as F

class ConstrainedRLAgent(nn.Module):
    def __init__(self, adjacency_matrix, input_size=2):
        super().__init__()
        hidden_size = adjacency_matrix.shape[0]  # must match the connectome size
        self.input_layer = nn.Linear(input_size, hidden_size)
        self.constrained_layer = ConstrainedLayer(adjacency_matrix)
        self.output_layer = nn.Linear(hidden_size, 2)  # 2 actions (arms)
        
    def forward(self, x):
        x = F.relu(self.input_layer(x))
        x = F.relu(self.constrained_layer(x))
        return self.output_layer(x)  # Q-values for each arm

class UnconstrainedRLAgent(nn.Module):
    def __init__(self, input_size=2, hidden_size=69):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 2)
        )
    
    def forward(self, x):
        return self.net(x)

# Create both agents
constrained_agent = ConstrainedRLAgent(adj_normalized)
unconstrained_agent = UnconstrainedRLAgent(hidden_size=n)

print("Constrained agent built")
print("Unconstrained agent built")
# Simple 2-armed bandit environment
# 5-armed bandit environment
class BanditEnv:
    def __init__(self, arm_rewards=[0.2, 0.4, 0.6, 0.75, 0.9]):
        self.arm_rewards = arm_rewards  # 5 arms, increasing difficulty
    
    def step(self, action):
        reward = 1.0 if np.random.rand() < self.arm_rewards[action] else 0.0
        return reward

class ConstrainedRLAgent(nn.Module):
    def __init__(self, adjacency_matrix, input_size=5, num_actions=5):  # Changed to 5 actions
        super().__init__()
        hidden_size = adjacency_matrix.shape[0]
        self.input_layer = nn.Linear(input_size, hidden_size)
        self.constrained_layer = ConstrainedLayer(adjacency_matrix)
        self.output_layer = nn.Linear(hidden_size, num_actions)  # 5 Q-values
        
    def forward(self, x):
        x = F.relu(self.input_layer(x))
        x = F.relu(self.constrained_layer(x))
        return self.output_layer(x)

class UnconstrainedRLAgent(nn.Module):
    def __init__(self, input_size=5, hidden_size=69, num_actions=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, num_actions)  # 5 Q-values
        )
    
    def forward(self, x):
        return self.net(x)

# Update training to handle variable action spaces
def train_agent(agent, env, episodes=500, learning_rate=0.01):
    optimizer = torch.optim.Adam(agent.parameters(), lr=learning_rate)
    rewards_history = []
    
    for episode in range(episodes):
        state = torch.zeros(1, 5)  # Changed input size to 5
        q_values = agent(state)
        
        # Epsilon-greedy
        epsilon = max(0.01, 0.1 * (1 - episode / episodes))
        if np.random.rand() < epsilon:
            action = np.random.randint(0, 5)  # 5 arms
        else:
            action = q_values.argmax(dim=1).item()
        
        reward = env.step(action)
        rewards_history.append(reward)
        
        target_q = torch.tensor(reward, dtype=torch.float32)
        loss = F.mse_loss(q_values[0, action], target_q)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    return rewards_history

# Train both on 5-arm bandit
env = BanditEnv()
constrained_agent = ConstrainedRLAgent(adj_normalized)
unconstrained_agent = UnconstrainedRLAgent()

constrained_rewards = train_agent(constrained_agent, env, episodes=500)
unconstrained_rewards = train_agent(unconstrained_agent, env, episodes=500)

print(f"Constrained avg (last 50): {np.mean(constrained_rewards[-50:]):.3f}")
print(f"Unconstrained avg (last 50): {np.mean(unconstrained_rewards[-50:]):.3f}")
def smooth(arr, window=10):
    return np.convolve(arr, np.ones(window)/window, mode='valid')
# Plot
plt.figure(figsize=(10, 6))
plt.plot(smooth(constrained_rewards, window=20), label='Constrained (Fly Brain)', linewidth=2)
plt.plot(smooth(unconstrained_rewards, window=20), label='Unconstrained (Standard NN)', linewidth=2)
plt.xlabel('Episode')
plt.ylabel('Reward')
plt.legend()
plt.title('5-Armed Bandit: Constrained vs Unconstrained Learning')
plt.grid()
plt.savefig('/Users/shlokbharati/5arm_bandit.png', dpi=150)
plt.show()