from torch import nn
from torch.nn.functional import elu

class FCNetwork(nn.Module):
    def __init__(self, model_cfg):
        super().__init__()

        self.fc_in = nn.Linear(model_cfg.in_shape, model_cfg.hidden_shape)

        self.fc_seq = nn.Sequential()
        for _ in range(model_cfg.hidden_count):
            self.fc_seq.append(nn.Linear(model_cfg.hidden_shape, model_cfg.hidden_shape))
            self.fc_seq.append(nn.ELU())

        self.fc_end = nn.Linear(model_cfg.hidden_shape, model_cfg.out_shape)

    def forward(self, x):
        x = elu(self.fc_in(x))
        x = self.fc_seq(x)
        x = elu(self.fc_end(x))

        return x
