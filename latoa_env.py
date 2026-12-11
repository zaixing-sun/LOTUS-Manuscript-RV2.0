"""The Gymnasium environment used to train the LATOA policy."""

import random

import gymnasium as gym
import numpy as np

from latoa import observation_size, training_reward
from lotus import Simulator
from lotus_data import GIB, MIB, PRECISION, Network, Node, Task, load_catalog


class LATOATrainingEnv(gym.Env):
    """Generate a fresh heterogeneous Zipf workload for each episode."""

    def __init__(self, edge_nodes=8, cloud_nodes=4, task_count=3000):
        if min(edge_nodes, cloud_nodes, task_count) < 1:
            raise ValueError("Training requires positive edge, cloud, and task counts")
        self.network = Network(edge_nodes, cloud_nodes, "heterogeneous", 70, 10, 40, 20, 40)
        self.task_count = task_count
        node_count = edge_nodes + cloud_nodes
        self.arrival_window = int(9 * task_count / node_count)
        if self.arrival_window < 1:
            raise ValueError("The training arrival window must be at least one second")
        self.action_space = gym.spaces.Discrete(node_count)
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(observation_size(node_count),), dtype=np.float32
        )
        self.images, self.layer_sizes = load_catalog()
        self.image_ids = tuple(sorted(self.images))
        # The original workload sampler shares NumPy's RNG with the rollout buffer.
        np.random.seed(42)
        # Advance past the eight feature weights drawn by the original environment.
        np.random.randn(8)
        self.simulator = None
        self.state = None
        self.task_index = 0

    def sample_tasks(self):
        count = self.task_count
        rate = count / self.arrival_window
        arrivals = np.cumsum(np.random.exponential(1.0 / rate, count))
        if arrivals[-1] > self.arrival_window:
            arrivals = arrivals / arrivals[-1] * self.arrival_window
        arrivals = np.round(arrivals, PRECISION)

        ranks = np.random.zipf(1.1, count)
        image_ids = [self.image_ids[(rank - 1) % len(self.image_ids)] for rank in ranks]
        input_sizes = np.exp(np.random.uniform(np.log(10 * 1024), np.log(800 * MIB), count)).astype(int)
        # Retain the original draws for task coordinates before sampling ingress nodes.
        for _ in range(2 * count):
            random.uniform(0, 70_000)
        densities = np.exp(np.random.uniform(np.log(100), np.log(1000), count)).astype(int)
        workloads = [round(size * density * 8 / 1e9, PRECISION) for size, density in zip(input_sizes, densities)]
        ingress_ids = [random.randint(1, self.network.edge_nodes) for _ in range(count)]
        return [
            Task(index, arrival, image_id, size, workload, ingress)
            for index, (arrival, image_id, size, workload, ingress) in enumerate(
                zip(arrivals, image_ids, input_sizes, workloads, ingress_ids), 1
            )
        ]

    def sample_nodes(self):
        nodes = []
        for node_id in range(1, self.network.edge_nodes + 1):
            containers = random.randint(12, 22)
            access_rate = np.random.randint(20 * MIB, 45 * MIB)
            cache_size = random.randint(20, 45) * GIB
            compute_rate = random.randint(4, 9)
            nodes.append(Node(node_id, containers, access_rate, cache_size, compute_rate))

        for node_id in range(self.network.edge_nodes + 1, self.action_space.n + 1):
            access_rate = np.random.randint(10, 20) * MIB
            nodes.append(Node(node_id, 22, access_rate, 45 * GIB, 9))
        return nodes

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.simulator = Simulator(
            self.network,
            self.sample_tasks(),
            self.sample_nodes(),
            self.images,
            self.layer_sizes,
            training=True,
        )
        self.task_index = 0
        self.state = self.simulator.observation(self.simulator.tasks[0])
        return self.state.copy(), {}

    def step(self, action):
        if self.simulator is None or self.task_index == self.task_count:
            raise RuntimeError("Reset the training environment before starting another episode")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid node action: {action}")

        action = int(action)
        simulator = self.simulator
        task = simulator.tasks[self.task_index]
        terminated = self.task_index + 1 == self.task_count
        reward = 0.0 if terminated else training_reward(self.state, action)
        simulator.assign(task, action + 1)
        simulator.advance_to_next_arrival(self.task_index)
        self.task_index += 1
        if terminated:
            self.state = np.zeros(self.observation_space.shape, dtype=self.observation_space.dtype)
        else:
            self.state = simulator.observation(simulator.tasks[self.task_index])
        return self.state.copy(), reward, terminated, False, {}
