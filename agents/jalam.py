import numpy as np
from base.agent import Agent
from base.game import SimultaneousGame, AgentID


class JALAM(Agent):

    def __init__(
        self,
        game: SimultaneousGame,
        agent: AgentID,
        alpha: float = 0.1,
        epsilon: float = 0.1,
        seed: int | None = None,
    ) -> None:
        super().__init__(game=game, agent=agent)
        np.random.seed(seed=seed)
        self.alpha = alpha
        self.epsilon = epsilon

        agents = list(self.game.agents)
        self.self_idx = agents.index(self.agent)
        self.other_agents = [a for a in agents if a != self.agent]

        # Q-tabla indexada por acción conjunta: Q[a_0, a_1, ..., a_{N-1}]
        shape = tuple(self.game.num_actions(a) for a in agents)
        self.Q = np.zeros(shape)

        # Modelo empírico de los demás agentes (Laplace smoothing = 1)
        self.count: dict[AgentID, np.ndarray] = {
            a: np.ones(self.game.num_actions(a)) for a in self.other_agents
        }
        self.learned_policy: dict[AgentID, np.ndarray] = {
            a: np.full(self.game.num_actions(a), 1.0 / self.game.num_actions(a))
            for a in self.other_agents
        }

    def _expected_Q(self) -> np.ndarray:
        """
        EQ[a] = sum_{a_otros} Q[..., a, ...] * prod_{otros} pi_otro[a_otro]

        Mueve el eje propio al frente y contrae el producto exterior de las
        políticas de los demás agentes sobre las dimensiones restantes.
        """
        Q_self_first = np.moveaxis(self.Q, self.self_idx, 0)
        if not self.other_agents:
            return Q_self_first.copy()
        # Producto exterior de las políticas de todos los demás agentes
        outer = self.learned_policy[self.other_agents[0]].copy()
        for a in self.other_agents[1:]:
            outer = np.multiply.outer(outer, self.learned_policy[a])
        # tensordot contrae las últimas len(other_agents) dims de Q_self_first
        # contra las dims de outer → resultado shape (n_self,)
        return np.tensordot(Q_self_first, outer, axes=len(self.other_agents))

    def update(self) -> None:
        actions = self.game.observe(self.agent)
        if actions is None:
            return
        r = self.game.reward(self.agent)
        # Actualizar Q para la acción conjunta observada
        idx = tuple(actions[a] for a in self.game.agents)
        self.Q[idx] += self.alpha * (r - self.Q[idx])
        # Actualizar modelo empírico de los demás agentes
        for a in self.other_agents:
            self.count[a][actions[a]] += 1
            self.learned_policy[a] = self.count[a] / self.count[a].sum()

    def action(self) -> int:
        self.update()
        EQ = self._expected_Q()
        action_list = list(self.game.action_iter(self.agent))
        if np.random.rand() < self.epsilon:
            return int(np.random.choice(action_list))
        return action_list[int(np.argmax(EQ))]

    def policy(self) -> np.ndarray:
        """Distribución epsilon-greedy sobre las acciones propias según EQ."""
        n = self.game.num_actions(self.agent)
        EQ = self._expected_Q()
        p = np.full(n, self.epsilon / n)
        p[int(np.argmax(EQ))] += 1.0 - self.epsilon
        return p
