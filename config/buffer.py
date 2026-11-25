from dataclasses import dataclass

@dataclass
class BufferCfg:
    size: int = 256_000
    batch_size: int = 128
