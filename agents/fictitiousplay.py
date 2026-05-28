from itertools import product
import numpy as np
from numpy import ndarray
from base.agent import Agent
from base.game import SimultaneousGame, AgentID

class FictitiousPlay(Agent):
    
    def __init__(self, game, agent, initial=None, seed=None):
        super().__init__(game=game, agent=agent)
        np.random.seed(seed=seed)
        
        self.count: dict[AgentID, ndarray] = {}
        for a in self.game.agents:
            if initial is not None:
                self.count[a] = np.array(initial[a], dtype=float)
            else:
                self.count[a] = np.random.randint(1, 10, size=self.game.num_actions(a)).astype(float)

        self.learned_policy: dict[AgentID, ndarray] = {}
        for a in self.game.agents:
            self.learned_policy[a] = self.count[a] / np.sum(self.count[a])

    def get_rewards(self):
        g = self.game.clone()
        agents_actions = list(map(lambda agent: list(g.action_iter(agent)), g.agents))
        rewards: dict[tuple, float] = {}
        for joint_action in product(*agents_actions):
            g.reset()
            action_dict = {agent: action for agent, action in zip(g.agents, joint_action)}
            g.step(action_dict)
            rewards[joint_action] = g.reward(self.agent)
        return rewards
    
    def get_utility(self):
        rewards = self.get_rewards()
        utility = np.zeros(self.game.num_actions(self.agent))
        self_idx = list(self.game.agents).index(self.agent)
        for joint_action, reward in rewards.items():
            a = joint_action[self_idx]
            prob = 1.0
            for i, other_agent in enumerate(self.game.agents):
                if other_agent != self.agent:
                    prob *= self.learned_policy[other_agent][joint_action[i]]
            utility[a] += reward * prob
        return utility
    
    def bestresponse(self):
        utility = self.get_utility()
        a = int(np.argmax(utility))
        return a
    
    def update(self):
        actions = self.game.observe(self.agent)
        if actions is None:
            return
        for agent in self.game.agents:
            self.count[agent][actions[agent]] += 1
            self.learned_policy[agent] = self.count[agent] / np.sum(self.count[agent])

    def action(self):
        self.update()
        return self.bestresponse()
    
    def policy(self):
        return self.learned_policy[self.agent]
    