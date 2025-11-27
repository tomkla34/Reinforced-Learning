import torch
import torch.nn as nn
import torch.optim as optim
from mastermind import MastermindEngine
import numpy as np


NUM_COLORS = 4
NUM_INPUT_GUESSES = 2


class MastermindAgent(nn.Module):
    def __init__(self, num_colors: int, num_input_guesses: int, code_length: int = 4, num_hidden_nodes: int = 128):
        super().__init__()
        self.num_colors = num_colors
        self.num_input_guesses = num_input_guesses
        self.code_length = code_length
        self.num_hidden_nodes = num_hidden_nodes

        self.seq = nn.Sequential(
            nn.Linear(num_input_guesses * (code_length + 4), num_hidden_nodes),
            nn.ReLU(),
            nn.Linear(num_hidden_nodes, num_hidden_nodes),
            nn.ReLU()
        )

        self.output_nodes = nn.ModuleList([nn.Linear(num_hidden_nodes, num_colors) for _ in range(code_length)])


    def forward(self, x: torch.Tensor):
        x = x.float()
        batch, num_input_guesses, num_guess_info = x.shape

        expected_guess_info = self.code_length + 4
        assert num_guess_info == expected_guess_info, (f"expected guess info length {expected_guess_info}, got {num_guess_info}")
        assert num_input_guesses == self.num_input_guesses, (f"expected guess input length {self.num_input_guesses}, got {num_input_guesses}")
        x = x.flatten(start_dim=1)
        x = self.seq(x)

        logits = torch.stack([out(x) for out in self.output_nodes], dim=1)
        # probs = torch.softmax(logits, dim=1)
        return logits


if __name__ == "__main__":
    gamma = 0.99
    lr = 1e-3
    num_episodes = 5000
    print_every = 100

    env = MastermindEngine(num_colors=NUM_COLORS, num_input_guesses=NUM_INPUT_GUESSES)
    agent = MastermindAgent(num_colors=NUM_COLORS, num_input_guesses=NUM_INPUT_GUESSES)
    optimizer = optim.Adam(agent.parameters(), lr=lr)
    
    for episode in range(1, num_episodes + 1):
        state = env.reset()  # (current_index, [(last_guess, last_feedback) for _ in range(num_input_guesses)])
        done = False

        log_probs = []   # speichere Log-Prob jeder gezogenen Aktion (pro timestep)
        rewards = []     # speichere scalar reward pro timestep

        while not done:
            state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0)  # (1, num_input_guesses, guess_info)
            
            logits = agent(state_tensor)
