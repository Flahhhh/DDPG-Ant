from dataclasses import dataclass, field

@dataclass
class ActorCfg:
    hidden_size: int = 256
    hidden_count: int = 3
    activation: str = "ELU"

@dataclass
class CriticCfg:
    hidden_size: int = 256
    hidden_count: int = 3
    activation: str = "ELU"

@dataclass
class ModelCfg:
    actor_cfg: ActorCfg = field(default_factory=ActorCfg)
    critic_cfg: CriticCfg = field(default_factory=CriticCfg)
