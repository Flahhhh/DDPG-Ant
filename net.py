from torch import nn
from torch.nn.functional import tanh

class FCNetwork(nn.Module):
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

        self.fc_in = nn.Linear(train_cfg.obs_space, model_cfg.hidden_shape)

        self.fc_seq = nn.Sequential()
        for _ in range(model_cfg.hidden_count):
            self.fc_seq.append(nn.Linear(model_cfg.hidden_shape, model_cfg.hidden_shape))
            self.fc_seq.append(self.activation)

        self.fc_end = nn.Linear(model_cfg.hidden_shape, train_cfg.action_space)

    def forward(self, x):
        x = self.activation(self.fc_in(x))
        x = self.fc_seq(x)
        x = tanh(self.fc_end(x))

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

        self.fc_in = nn.Linear(train_cfg.obs_space, model_cfg.hidden_shape)

        self.fc_seq = nn.Sequential()
        for _ in range(model_cfg.hidden_count):
            self.fc_seq.append(nn.Linear(model_cfg.hidden_shape, model_cfg.hidden_shape))
            self.fc_seq.append(self.activation)

        self.fc_end = nn.Linear(model_cfg.hidden_shape, 1)

    def forward(self, x):
        x = self.activation(self.fc_in(x))
        x = self.fc_seq(x)
        x = self.fc_end(x)

        return x
