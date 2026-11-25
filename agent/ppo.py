from datetime import datetime
from copy import deepcopy
import os

from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
from torch.optim import AdamW
from torch import nn

from net import FCNetwork, FVNetwork
from buffer import ReplayBuffer

class PPO:
    def __init__(self, train_cfg, model_cfg, buffer_cfg):
        self.train_cfg = train_cfg
        self.model_cfg = model_cfg
        self.buffer_cfg = buffer_cfg

        self.actor = FCNetwork(train_cfg, model_cfg.actor_cfg)
        self.actor_optimizer = AdamW(self.actor.parameters(), lr=train_cfg.actor_lr)

        self.critic = FVNetwork(train_cfg, model_cfg.critic_cfg)
        self.critic_target = deepcopy(self.critic)
        self.critic_optimizer = AdamW(self.critic.parameters(), lr=train_cfg.critic_lr)

        self.critic_loss = nn.HuberLoss()

        self.buffer = ReplayBuffer(train_cfg, buffer_cfg)
        self.env = None
        self.gamma = self.train_cfg.gamma

        self.root_dir = f"logs/{train_cfg.name}-{datetime.now().strftime('%Y-%m-%d %H:%M')}"
        self.writer = SummaryWriter(self.root_dir)

    def init_dirs(self):
        if not os.path.isdir("logs"):
            os.makedirs("logs")
        if not os.path.isdir(self.root_dir):
            os.makedirs(self.root_dir)
        if not os.path.isdir(os.path.join(self.root_dir, "Models")):
            os.makedirs(os.path.join(self.root_dir, "Models"))

    def train(self, env):
        self.init_dirs()
        self.env = env

        for e in tqdm(range(1, self.train_cfg.epochs+1)):
            self.train_epoch()
            if e % self.train_cfg.model_save_freq == 0:
                self.save_model()


    def train_epoch(self):

        game_data = self.play_epoch()
        update_data = self.update_model()

        self.writer.add_scalar("sum_reward", game_data["sum_reward"])
        self.writer.add_scalar("mean_reward", game_data["mean_reward"])
        self.writer.add_scalar("critic_loss", update_data["critic_loss"])
        self.writer.add_scalar("actor_loss", update_data["actor_loss"])

    def save_model(self):
        ...

    def play_epoch(self):
        sum_reward = 0
        c = 0

        state, _ = self.env.reset()
        done = False

        while not done:
            action = self.actor(state, exploration=True)
            next_state, reward, done, trunc, _ = self.env.step(action)
            sum_reward += reward

            done = done | trunc
            self.buffer.add_sample(state, action, reward, next_state, done)
            state = next_state

        return {"sum_reward": sum_reward, "mean_reward": sum_reward/c if c!=0 else 0}

    def update_model(self):
        states, actions, rewards, next_states, dones = self.buffer.sample()

        next_actions = self.actor(next_states)
        critic_target = rewards + self.gamma * dones * self.critic_target(next_states, next_actions)
        critic_value = self.critic(states, actions)
        critic_loss = self.critic_loss(critic_target, critic_value)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()


        actor_loss = -self.critic(states, self.actor(states))

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        return {"critic_loss": critic_loss, "actor_loss": actor_loss}
