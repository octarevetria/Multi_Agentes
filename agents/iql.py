import numpy as np
from base.agent import Agent
from base.game import SimultaneousGame, AgentID


class IQL(Agent):

    def __init__(
        self,
        game: SimultaneousGame,
        agent: AgentID,
        alpha: float = 0.1,
        epsilon: float = 0.1,
        seed: int | None = None,
    ):
        super().__init__(game=game, agent=agent)
        np.random.seed(seed=seed)
        self.alpha = alpha
        self.epsilon = epsilon

        n = self.game.num_actions(self.agent)
        self.Q = np.zeros(n)

    def update(self):
        actions = self.game.observe(self.agent)
        if actions is None:
            return
        a = actions[self.agent]
        r = self.game.reward(self.agent)

        self.Q[a] += self.alpha * (r - self.Q[a])

    def action(self):
        self.update()
        action_list = list(self.game.action_iter(self.agent))
        if np.random.rand() < self.epsilon:
            return int(np.random.choice(action_list))
        return action_list[int(np.argmax(self.Q))]

    def policy(self):
        n = self.game.num_actions(self.agent)
        p = np.full(n, self.epsilon / n)
        p[int(np.argmax(self.Q))] += 1.0 - self.epsilon
        return p
