import numpy as np
from tqdm import tqdm
from numpy import ndarray
from base.game import AlternatingGame, AgentID, ObsType
from base.agent import Agent

class Node():

    def __init__(self, game: AlternatingGame, obs: ObsType) -> None:
        self.game = game
        self.agent = game.agent_selection
        self.obs = obs
        self.num_actions = self.game.num_actions(self.agent)
        self.cum_regrets = np.zeros(self.num_actions)
        self.curr_policy = np.full(self.num_actions, 1/self.num_actions)
        self.sum_policy = self.curr_policy.copy()
        self.learned_policy = self.curr_policy.copy()
        self.niter = 1

        self.actions = list(game.available_actions())
        self.legal_mask = np.zeros(self.num_actions)
        self.legal_mask[self.actions] = 1.0
        n_legal = self.legal_mask.sum()

        self.curr_policy = self.legal_mask / n_legal
        self.sum_policy = self.curr_policy.copy()
        self.learned_policy = self.curr_policy.copy()


    def regret_matching(self):

        positive = np.maximum(self.cum_regrets, 0) * self.legal_mask
        total = positive.sum()
        if total > 0:
            self.curr_policy = positive / total
        else:
            self.curr_policy = self.legal_mask / self.legal_mask.sum()

    def update(self, utility, node_utility, probability) -> None:
        agent_idx = self.game.agent_name_mapping[self.agent]
        others_mask = np.ones(len(probability), dtype=bool)
        others_mask[agent_idx] = False
        cf_reach = np.prod(probability[others_mask])
        own_reach = probability[agent_idx]
        self.cum_regrets += self.legal_mask * cf_reach * (utility - node_utility)
        self.sum_policy += own_reach * self.curr_policy
        self.niter += 1

        self.regret_matching()

        total = self.sum_policy.sum()
        if total > 0:
            self.learned_policy = self.sum_policy / total
        else:
            self.learned_policy = self.legal_mask / self.legal_mask.sum()

    def policy(self):
        return self.learned_policy

class CounterFactualRegret(Agent):

    def __init__(self, game: AlternatingGame, agent: AgentID) -> None:
        super().__init__(game, agent)
        self.node_dict: dict[ObsType, Node] = {}

    def action(self):
        try:
            node = self.node_dict[self.game.observe(self.agent)]
            a = np.argmax(np.random.multinomial(1, node.policy(), size=1))
            return a
        except:
            print('Node does not exist. Playing random.')
            return np.random.choice(self.game.available_actions())
    
    def train(self, niter=1000):
        for _ in tqdm(range(niter), desc="Training CFR"):
            _ = self.cfr()

    def cfr(self):
        game = self.game.clone()
        utility: dict[AgentID, float] = dict()
        for agent in self.game.agents:
            game.reset()
            probability = np.ones(game.num_agents)
            utility[agent] = self.cfr_rec(game=game, agent=agent, probability=probability)

        return utility 

    def cfr_rec(self, game: AlternatingGame, agent: AgentID, probability: ndarray):

        # caso terminal: utilidad del jugador que recorre
        if game.terminated():
            return game.reward(agent)

        current = game.agent_selection
        obs = game.observe(current)

        if obs not in self.node_dict:
            self.node_dict[obs] = Node(game=game, obs=obs)
        node = self.node_dict[obs]

        current_idx = game.agent_name_mapping[current]
        action_utility = np.zeros(node.num_actions)
        node_utility = 0.0

        # recorrer cada accion legal y acumular utilidades
        for a in node.actions:
            next_game = game.clone()
            next_game.step(a)
            next_prob = probability.copy()
            next_prob[current_idx] *= node.curr_policy[a]
            action_utility[a] = self.cfr_rec(next_game, agent, next_prob)
            node_utility += node.curr_policy[a] * action_utility[a]

        if current == agent:
            node.update(action_utility, node_utility, probability)

        return node_utility
        
