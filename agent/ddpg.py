from datetime import datetime
from copy import deepcopy
import os

import torch
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
from torch.optim import AdamW
from torch import nn

from net import FCNetwork, FVNetwork
from buffer import ReplayBuffer

class DDPG:
    def __init__(self, train_cfg, model_cfg, buffer_cfg):
        self.train_cfg = train_cfg
        self.model_cfg = model_cfg
        self.buffer_cfg = buffer_cfg

        self.actor = FCNetwork(train_cfg, model_cfg.actor_cfg)
        self.actor_optimizer = AdamW(self.actor.parameters(), lr=train_cfg.actor_lr, amsgrad=True)
        self.actor_target = deepcopy(self.actor)

        self.critic = FVNetwork(train_cfg, model_cfg.critic_cfg)
        self.critic_target = deepcopy(self.critic)
        self.critic_optimizer = AdamW(self.critic.parameters(), lr=train_cfg.critic_lr, amsgrad=True)

        self.critic_loss = nn.HuberLoss(delta=10)

        self.buffer = ReplayBuffer(train_cfg, buffer_cfg)
        self.env = None
        self.gamma = self.train_cfg.gamma

        self.root_dir = f"logs/{train_cfg.name}-{datetime.now().strftime('%Y-%m-%d %H:%M')}"
        self.model_dir = os.path.join(self.root_dir, "Models")
        self.writer = SummaryWriter(self.root_dir)

    def init_dirs(self):
        if not os.path.isdir("logs"):
            os.makedirs("logs")
        if not os.path.isdir(self.root_dir):
            os.makedirs(self.root_dir)
        if not os.path.isdir(self.model_dir):
            os.makedirs(self.model_dir)

    def train(self, env):
        self.init_dirs()
        self.env = env

        for e in tqdm(range(1, self.train_cfg.epochs+1)):
            self.train_epoch(e)
            if e % self.train_cfg.model_save_freq == 0:
                self.save_model(e)


    def train_epoch(self, epoch):

        game_data = self.play_epoch()

        if self.buffer.entries >= self.buffer_cfg.train_start_size:
            # Делаем, например, 50 шагов обновления за один эпизод
            critic_losses = []
            actor_losses = []
            for _ in range(100):
                update_data = self.update_model()
                critic_losses.append(update_data["critic_loss"].item())
                actor_losses.append(update_data["actor_loss"].item())

            # Логируем среднее значение за эпизод
            self.writer.add_scalar("model/critic_loss", sum(critic_losses) / len(critic_losses), epoch)
            self.writer.add_scalar("model/actor_loss", sum(actor_losses) / len(actor_losses), epoch)

        self.writer.add_scalar("env/sum_reward", game_data["sum_reward"], epoch)
        self.writer.add_scalar("env/mean_reward", game_data["mean_reward"], epoch)
        self.writer.add_scalar("model/exploration_ration", self.actor.exploration_ratio, epoch)

        self.update_targets()
        self.actor.update_exploration()

    def update_targets(self):
        with torch.no_grad():
            for p_t, p in zip(self.critic_target.parameters(), self.critic.parameters()):
                p_t.copy_((1-self.train_cfg.critic_tau)*p_t + self.train_cfg.critic_tau*p)

            for p_t, p in zip(self.actor_target.parameters(), self.actor.parameters()):
                p_t.copy_((1-self.train_cfg.actor_tau)*p_t + self.train_cfg.actor_tau*p)

    def save_model(self, epoch):
        model_file = os.path.join(self.model_dir, f"{self.train_cfg.name}-{epoch}.pt")
        data = {
            "name": self.train_cfg.name,
            "epochs": epoch,
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
        }

        torch.save(data, model_file)

    def play_epoch(self):
        sum_reward = 0
        c = 0

        state, _ = self.env.reset()
        done = False
        trunc = False

        while not done and not trunc:
            action = self.actor(torch.tensor(state, dtype=torch.float32), exploration=True).detach().cpu().numpy()
            next_state, reward, done, trunc, _ = self.env.step(action)
            sum_reward += reward

            self.buffer.add_sample(torch.tensor(state), torch.tensor(action), reward, torch.tensor(next_state), done)

            state = next_state
            c += 1

        return {"sum_reward": sum_reward, "mean_reward": sum_reward/c if c!=0 else 0}

    def update_model(self):
        states, actions, rewards, next_states, dones = self.buffer.sample()

        next_actions = self.actor_target(next_states).detach()
        #print(states.shape, actions.shape, rewards.shape, next_actions.shape, dones.shape, next_actions.shape)

        critic_target = rewards + self.gamma * (1-dones) * self.critic_target(next_states, next_actions).detach()
        critic_value = self.critic(states, actions)
        critic_loss = self.critic_loss(critic_target, critic_value)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.train_cfg.critic_grad_norm)
        self.critic_optimizer.step()


        actor_loss = -self.critic(states, self.actor(states)).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.train_cfg.actor_grad_norm)
        self.actor_optimizer.step()

        return {"critic_loss": critic_loss, "actor_loss": actor_loss}
