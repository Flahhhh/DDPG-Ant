from gymnasium import make

from agent import PPO
from config import TrainCfg, ModelCfg, BufferCfg

if __name__ == "__main__":
    env = make("Ant-v5")

    ppo = PPO(TrainCfg(), ModelCfg(), BufferCfg())
    ppo.train(env)
