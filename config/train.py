from dataclasses import dataclass

@dataclass
class TrainCfg:
    name: str = "DDPG-Ant"
    model_save_freq: int = 500

    epochs: int = 32_000
    obs_space: int = 105
    action_space: int = 8

    actor_lr: float = 0.05
    critic_lr: float = 0.05
    critic_update_ration: float = 0.005

    gamma: float = 0.99
