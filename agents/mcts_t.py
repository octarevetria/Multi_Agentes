from base.game import AlternatingGame, AgentID, ActionType
from base.agent import Agent
from math import log, sqrt
import numpy as np
from typing import Callable

class MCTSNode:
    def __init__(self, parent: 'MCTSNode', game: AlternatingGame, action: ActionType):
        self.parent = parent
        self.game = game
        self.action = action
        self.children = []
        self.explored_children = 0
        self.visits = 0
        self.value = 0
        self.cum_rewards = np.zeros(len(game.agents))
        self.agent = self.game.agent_selection

def ucb(node, C=sqrt(2)) -> float:
    agent_idx = node.game.agent_name_mapping[node.agent]
    return node.cum_rewards[agent_idx] / node.visits + C * sqrt(log(node.parent.visits)/node.visits)

def uct(node: MCTSNode, agent: AgentID) -> MCTSNode:
    child = max(node.children, key=ucb)
    return child

class MonteCarloTreeSearch(Agent):
    def __init__(self, game: AlternatingGame, agent: AgentID, simulations: int=100, rollouts: int=10, selection: Callable[[MCTSNode, AgentID], MCTSNode]=uct) -> None:
        """
        Parameters:
            game: alternating game associated with the agent
            agent: agent id of the agent in the game
            simulations: number of MCTS simulations (default: 100)
            rollouts: number of MC rollouts (default: 10)
            selection: tree search policy (default: uct)
        """
        super().__init__(game=game, agent=agent)
        self.simulations = simulations
        self.rollouts = rollouts
        self.selection = selection
        
    def action(self) -> ActionType:
        a, _ = self.mcts()
        return a

    def mcts(self) -> (ActionType, float):

        root = MCTSNode(parent=None, game=self.game, action=None)

        for i in range(self.simulations):

            node = root
            node.game = self.game.clone()

            #print(i)
            #node.game.render()

            # selection
            #print('selection')
            node = self.select_node(node=node)

            # expansion
            #print('expansion')
            self.expand_node(node)

            # rollout
            #print('rollout')
            rewards = self.rollout(node)

            #update values / Backprop
            self.backprop(node, rewards)

        action, value = self.action_selection(root)

        return action, value

    def backprop(self, node, rewards):
        curr_node = node
        while curr_node is not None:
            curr_node.visits += 1
            if curr_node.parent is not None:
                chooser = curr_node.parent.agent
                chooser_idx = curr_node.game.agent_name_mapping[chooser]
                node_idx = curr_node.game.agent_name_mapping[curr_node.agent]
                curr_node.cum_rewards[node_idx] += rewards[chooser_idx]
                curr_node.value = curr_node.cum_rewards[node_idx] / curr_node.visits
            curr_node = curr_node.parent

    def rollout(self, node):
        rewards = np.zeros(len(self.game.agents))

        for _ in range(self.rollouts):
            sim = node.game.clone()
            while not sim.terminated():
                sim.step(np.random.choice(sim.available_actions()))
            for agent in sim.agents:
                rewards[sim.agent_name_mapping[agent]] += sim.reward(agent)
        if self.rollouts > 0:
            rewards /= self.rollouts

        return rewards

    def select_node(self, node: MCTSNode) -> MCTSNode:
        curr_node = node
        while curr_node.children:
            if curr_node.explored_children < len(curr_node.children):

                child = curr_node.children[curr_node.explored_children]
                curr_node.explored_children += 1
                curr_node = child

            else:
                curr_node = self.selection(curr_node, curr_node.agent)
        return curr_node

    def expand_node(self, node) -> None:
        if not node.game.terminated() and not node.children:
            for action in node.game.available_actions():
                child_game = node.game.clone()
                child_game.step(action)
                child = MCTSNode(parent=node, game=child_game, action=action)
                node.children.append(child)

    def action_selection(self, node: MCTSNode) -> (ActionType, float):
        action: ActionType = None
        value: float = 0
        best = float('-inf')
        for child in node.children:
            if child.visits == 0:
                continue
            if child.value > best:
                best = child.value
                action = child.action
                value = child.value
        return action, value