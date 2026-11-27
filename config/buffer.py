from dataclasses import dataclass

@dataclass
class BufferCfg:
    size: int = 512_000
    batch_size: int = 1024
    train_start_size_ratio: float = 0.3
    train_start_size: int = int(size * train_start_size_ratio)
