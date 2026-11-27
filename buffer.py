import torch
import numpy as np

class ReplayBuffer:
    def __init__(self, train_cfg, buffer_cfg):
        self.size = buffer_cfg.size
        self.batch_size = buffer_cfg.batch_size

        self.states = torch.zeros((self.size, train_cfg.obs_space))
        self.actions = torch.zeros((self.size, train_cfg.action_space))
        self.rewards = torch.zeros((self.size, 1))
        self.next_states = torch.zeros((self.size, train_cfg.obs_space))
        self.dones = torch.zeros((self.size, 1))

        self.entries = 0
        self.entry_idx = 0

    def add_sample(self, state, action, reward, next_state, done):
        self.states[self.entry_idx] = state
        self.actions[self.entry_idx] = action
        self.rewards[self.entry_idx] = reward
        self.next_states[self.entry_idx] = next_state
        self.dones[self.entry_idx] = done

        self.entries = min(self.entries+1, self.size)
        self.entry_idx = (self.entry_idx+1) % self.size

    def sample(self):
        idxs = np.random.randint(0, self.entries, size=self.batch_size)

        return (
            self.states[idxs], self.actions[idxs],
            self.rewards[idxs], self.next_states[idxs], self.dones[idxs]
        )
