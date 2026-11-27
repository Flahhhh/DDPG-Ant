from dataclasses import dataclass

@dataclass
class TrainCfg:
    name: str = "DDPG-Ant"
    model_save_freq: int = 500

    epochs: int = 6_000
    obs_space: int = 105
    action_space: int = 8
    min_action: float = -1.0
    max_action: float = 1.0

    actor_lr: float = 0.0003
    actor_grad_norm: float = 0.5
    actor_tau: float = 0.0005
    critic_lr: float = 0.001
    critic_grad_norm: float = 1.0
    critic_tau: float = 0.0005

    gamma: float = 1
    init_exploration_ratio: float = 0.3
    exploration_decaying_steps: int = int(epochs * 0.9)
