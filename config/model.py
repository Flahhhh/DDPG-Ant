from dataclasses import dataclass

@dataclass
class ActorCfg:
    hidden_size: int = 128
    hidden_count: int = 3
    activation: str = "ELU"

@dataclass
class CriticCfg:
    hidden_size: int = 128
    hidden_count: int = 3
    activation: str = "ELU"

@dataclass
class ModelCfg:
    actor_cfg: ActorCfg = ActorCfg()
    critic_cfg: CriticCfg = CriticCfg()
