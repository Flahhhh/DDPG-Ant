import torch
from torch import nn
from torch.nn.functional import tanh

class FCNetwork(nn.Module):
    def __init__(self, train_cfg, model_cfg):
        super().__init__()
        self.action_space = train_cfg.action_space

        if model_cfg.activation == "ELU":
            self.activation = nn.ELU()
        elif model_cfg.activation == "GELU":
            self.activation = nn.GELU()
        elif model_cfg.activation == "SiLU":
            self.activation = nn.SiLU()
        elif model_cfg.activation == "LeakyReLU":
            self.activation = nn.LeakyReLU()
        else:
            self.activation = nn.ReLU()

        self.fc_in = nn.Linear(train_cfg.obs_space, model_cfg.hidden_size)

        self.fc_seq = nn.Sequential()
        for _ in range(model_cfg.hidden_count):
            self.fc_seq.append(nn.Linear(model_cfg.hidden_size, model_cfg.hidden_size))
            self.fc_seq.append(self.activation)

        self.fc_end = nn.Linear(model_cfg.hidden_size, train_cfg.action_space)

        self.action_min_v = train_cfg.min_action
        self.action_max_v = train_cfg.max_action
        self.exploration_ratio = train_cfg.init_exploration_ratio
        self.exploration_decay_value = train_cfg.init_exploration_ratio / train_cfg.exploration_decaying_steps

    def update_exploration(self):
        self.exploration_ratio = max(0, self.exploration_ratio - self.exploration_decay_value)

    def forward(self, x, exploration=False):
        batch = None
        if len(x.shape) > 1:
            batch = x.shape[0]

        x = self.activation(self.fc_in(x))
        x = self.fc_seq(x)
        x = tanh(self.fc_end(x))

        if exploration:
            if batch is None:
                explore_add = torch.normal(mean=0, std=self.exploration_ratio, size=(self.action_space,))
            else:
                explore_add = torch.normal(mean=0, std=self.exploration_ratio, size=(batch, self.action_space))
            x = (explore_add + x).clip(self.action_min_v, self.action_max_v)

        return x

class FVNetwork(nn.Module):
    def __init__(self, train_cfg, model_cfg):
        super().__init__()

        if model_cfg.activation == "ELU":
            self.activation = nn.ELU()
        elif model_cfg.activation == "GELU":
            self.activation = nn.GELU()
        elif model_cfg.activation == "SiLU":
            self.activation = nn.SiLU()
        elif model_cfg.activation == "LeakyReLU":
            self.activation = nn.LeakyReLU()
        else:
            self.activation = nn.ReLU()

        self.fc_in = nn.Linear(train_cfg.obs_space+train_cfg.action_space, model_cfg.hidden_size)

        self.fc_seq = nn.Sequential()
        for _ in range(model_cfg.hidden_count):
            self.fc_seq.append(nn.Linear(model_cfg.hidden_size, model_cfg.hidden_size))
            self.fc_seq.append(self.activation)

        self.fc_end = nn.Linear(model_cfg.hidden_size, 1)

    def forward(self, x, a):
        x = torch.cat([x, a], dim=-1)

        x = self.activation(self.fc_in(x))
        x = self.fc_seq(x)
        x = self.fc_end(x)

        return x
