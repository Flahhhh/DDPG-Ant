from torch.optim import AdamW

from net import FCNetwork, FVNetwork
from buffer import ReplayBuffer

class PPO:
    def __init__(self, training_cfg, model_cfg, buffer_cfg):
        self.training_cfg = training_cfg
        self.model_cfg = model_cfg
        self.buffer_cfg = buffer_cfg

        self.actor = FCNetwork(model_cfg)
        self.actor_target = FCNetwork(model_cfg)
        self.actor_optimizer = AdamW(self.actor.parameters())

        self.critic = FVNetwork(model_cfg)
        self.critic_optimizer = AdamW(self.critic.parameters())

        self.buffer = ReplayBuffer(buffer_cfg)
        self.env = None

    def train(self, env):
        self.env = env

        for _ in range(epochs):
            self.train_epoch()

    def train_epoch(self):
        self.buffer.reset()
        self.play_epoch()
        self.update_model()

    def play_epoch(self):
        state, _ = self.env.reset()
        done = False

        while not done:
            action, logits = self.actor(state)
            next_state, reward, done, trunc, _ = self.env.step(action)

            done = done | trunc
            self.buffer.add_sample(state, action, logits, reward, next_state, done)
            state = next_state

    def update_model(self):
        states, actions, logits, rewards, next_states, dones = self.buffer.sample()
        