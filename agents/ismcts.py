from math import log, sqrt
import numpy as np
from base.game import AlternatingGame, AgentID, ActionType
from base.agent import Agent


class ISMCTSNode:
    def __init__(self, n_agents: int, num_actions: int, agent: AgentID):
        self.agent = agent                                   # jugador que mueve en este info-set
        self.n_agents = n_agents
        self.num_actions = num_actions
        self.visits = np.zeros(num_actions)                  # veces que se eligio cada accion
        self.avails = np.zeros(num_actions)                  # veces que cada accion estuvo disponible
        self.rewards = np.zeros((num_actions, n_agents))     # recompensa acumulada por accion (vector por agente)
        self.total_visits = 0


class InformationSetMCTS(Agent):
    def __init__(self, game: AlternatingGame, agent: AgentID, simulations: int = 1000, C: float = sqrt(2)) -> None:
        """
        Parameters:
            game: juego asociado al agente
            agent: id del agente
            simulations: cantidad de determinizaciones/iteraciones ISMCTS (default 1000)
            C: constante de exploracion de UCB (default sqrt(2))
        """
        super().__init__(game=game, agent=agent)
        self.simulations = simulations
        self.C = C
        self.n_agents = len(game.agents)
        self.tree: dict = {}

    def action(self) -> ActionType:
        self.tree = {}
        for _ in range(self.simulations):
            state = self.determinize()
            self._iterate(state)

        root_obs = self.game.observe(self.agent)
        node = self.tree.get(root_obs)
        legal = list(self.game.available_actions())
        if node is None or all(node.visits[a] == 0 for a in legal):
            # sin informacion util: jugar al azar
            return np.random.choice(legal)
        # accion mas visitada (eleccion robusta en MCTS)
        return max(legal, key=lambda a: node.visits[a])

    def determinize(self) -> AlternatingGame:
        g = self.game.clone()
        idx = g.agent_name_mapping[self.agent]
        # Caso juegos tipo Kuhn: re-samplear cartas ocultas dejando fija la propia.
        if hasattr(g, '_hand') and hasattr(g, '_cards'):
            hand = list(g._hand)
            known = hand[idx]
            deck = [c for c in g._cards if c != known]
            np.random.shuffle(deck)
            j = 0
            for i in range(len(hand)):
                if i != idx:
                    hand[i] = deck[j]
                    j += 1
            g._hand = np.array(hand)
        elif hasattr(g, 'random_change'):
            g = g.random_change(self.agent)
        # else: sin re-sampleo (p.ej. Leduc); se usa el clon tal cual.
        return g

    def _get_node(self, obs, state: AlternatingGame) -> ISMCTSNode:
        if obs not in self.tree:
            current = state.agent_selection
            num_actions = state.num_actions(current)
            self.tree[obs] = ISMCTSNode(self.n_agents, num_actions, current)
        return self.tree[obs]

    def _ucb_select(self, node: ISMCTSNode, legal, agent_idx: int) -> ActionType:
        best_a, best_val = None, float('-inf')
        for a in legal:
            q = node.rewards[a][agent_idx] / node.visits[a]
            explore = self.C * sqrt(log(node.avails[a]) / node.visits[a]) if node.avails[a] > 0 else 0.0
            val = q + explore
            if val > best_val:
                best_val, best_a = val, a
        return best_a

    def _iterate(self, state: AlternatingGame) -> None:
        path = []          # lista de (node, action, legal_actions)
        expanded = False

        # SELECCION + EXPANSION
        while not state.terminated() and not expanded:
            current = state.agent_selection
            obs = state.observe(current)
            node = self._get_node(obs, state)
            agent_idx = state.agent_name_mapping[current]
            legal = list(state.available_actions())
            untried = [a for a in legal if node.visits[a] == 0]
            if untried:
                a = np.random.choice(untried)
                expanded = True            # expandimos una accion nueva y pasamos al rollout
            else:
                a = self._ucb_select(node, legal, agent_idx)
            path.append((node, a, legal))
            state.step(a)

        # SIMULACION (rollout aleatorio hasta terminar)
        while not state.terminated():
            state.step(np.random.choice(state.available_actions()))

        # recompensas finales como vector indexado por agent_name_mapping
        rewards = np.array([state.reward(ag) for ag in state.agents], dtype=float)

        # BACKPROPAGATION: para cada nodo del camino se actualizan visitas, recompensas
        # y la disponibilidad de TODAS las acciones que eran legales en ese punto.
        for node, a, legal in path:
            node.total_visits += 1
            node.visits[a] += 1
            node.rewards[a] += rewards
            for la in legal:
                node.avails[la] += 1


# alias por compatibilidad con el estilo de los demas agentes
ISMCTS = InformationSetMCTS
