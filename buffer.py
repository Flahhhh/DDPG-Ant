import torch
import numpy as np

class ReplayBuffer:
    def __init__(self, buffer_cfg):
        self.size = buffer_cfg.size
        self.batch_size = buffer_cfg.batch_size

        self.states = torch.zeros((self.size, buffer_cfg.state_shape))
        self.actions = torch.zeros((self.size, buffer_cfg.action_shape))
        self.logits = torch.zeros((self.size, buffer_cfg.action_shape))
        self.rewards = torch.zeros((self.size, 1))
        self.next_states = torch.zeros((self.size, buffer_cfg.state_shape))
        self.dones = torch.zeros((self.size, 1))

        self.entries = 0
        self.entry_idx = 0

    def add_sample(self, state, action, logit, reward, next_state, done):
        self.states[self.entry_idx] = state
        self.actions[self.entry_idx] = action
        self.logits[self.entry_idx] = logit
        self.rewards[self.entry_idx] = reward
        self.next_states[self.entry_idx] = next_state
        self.dones[self.entry_idx] = done

        self.entries = min(self.entries+1, self.size)
        self.entry_idx = (self.entry_idx+1) % self.size

    def sample(self):
        idxs = np.random.sample(self.entries)

        return (
            self.states[idxs], self.actions[idxs], self.logits[idxs],
            self.rewards[idxs], self.next_states[idxs], self.dones[idxs]
        )

    def reset(self):
        ...