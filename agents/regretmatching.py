import numpy as np
from base.agent import Agent
from base.game import SimultaneousGame, AgentID, ActionDict

class RegretMatching(Agent):

    def __init__(self, game, agent, initial=None, seed=None):
        super().__init__(game=game, agent=agent)
        if (initial is None):
            self.curr_policy = np.full(self.game.num_actions(self.agent), 1/self.game.num_actions(self.agent))
        else:
            self.curr_policy = initial.copy()
        self.cum_regrets = np.zeros(self.game.num_actions(self.agent))
        self.sum_policy = self.curr_policy.copy()
        self.learned_policy = self.curr_policy.copy()
        self.niter = 1
        np.random.seed(seed=seed)

    def regrets(self, played_actions):
        actions = played_actions.copy()
        a = actions[self.agent]
        g = self.game.clone()
        u = np.zeros(g.num_actions(self.agent), dtype=float)
        for alt_action in g.action_iter(self.agent):
            actions[self.agent] = alt_action
            g.reset()
            g.step(actions)
            u[alt_action] = g.reward(self.agent)
        r = u - u[a]
        return r
    
    def regret_matching(self):
        positive = np.maximum(self.cum_regrets, 0)
        total = positive.sum()
        if total > 0:
            self.curr_policy = positive / total
        else:
            n = self.game.num_actions(self.agent)
            self.curr_policy = np.full(n, 1.0 / n)
        self.sum_policy += self.curr_policy

    def update(self):
        actions = self.game.observe(self.agent)
        if actions is None:
            return
        regrets = self.regrets(actions)
        self.cum_regrets += regrets
        self.regret_matching()
        self.niter += 1
        self.learned_policy = self.sum_policy / self.niter

    def action(self):
        self.update()
        return np.argmax(np.random.multinomial(1, self.curr_policy, size=1))
    
    def policy(self):
        return self.learned_policy
