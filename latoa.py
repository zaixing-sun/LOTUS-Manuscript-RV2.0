"""Layer-aware task offloading (LATOA) and the A2C observation."""

import hashlib
from pathlib import Path

import numpy as np
from stable_baselines3 import A2C
import torch

from lotus_data import GIB, MIB, PRECISION, read_json


MODELS = Path(__file__).resolve().parent / "models"
TASK_FEATURES = 4
NODE_FEATURES = 9


def observation_size(node_count):
    return TASK_FEATURES + NODE_FEATURES * node_count


def load_policy(network, checkpoint=None):
    topology = (network.edge_nodes, network.cloud_nodes)
    if checkpoint is None:
        filename = f"{topology[0]}_{topology[1]}.zip"
        checksums = read_json(MODELS / "sha256.json")
        if filename not in checksums:
            raise ValueError(f"No bundled A2C checkpoint for {topology[0]} edge and {topology[1]} cloud nodes")
        checkpoint = MODELS / filename
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != checksums[filename]["release_sha256"]:
            raise ValueError(f"A2C checkpoint checksum differs for {filename}")

    model = A2C.load(checkpoint, device="cpu")
    node_count = sum(topology)
    if model.observation_space.shape != (observation_size(node_count),) or model.action_space.n != node_count:
        raise ValueError(f"A2C checkpoint dimensions differ for {checkpoint}")
    if tuple(getattr(model, "lotus_topology", topology)) != topology:
        raise ValueError(f"A2C checkpoint topology differs for {checkpoint}")
    model.policy.set_training_mode(False)
    return model.policy


def select_node(policy, state, eligible):
    """Select the most probable eligible node under the trained policy."""
    with torch.inference_mode():
        observation, _ = policy.obs_to_tensor(state)
        distribution = policy.get_distribution(observation).distribution
        preferred = int(distribution.probs[0].argmax()) + 1
        logits = distribution.logits[0].cpu().numpy()
    selected = preferred if preferred in eligible else max(eligible, key=lambda node: logits[node - 1])
    return selected, preferred


def training_reward(state, action):
    """Use the selected node's pre-assignment estimates in the reward equation."""
    start = TASK_FEATURES + NODE_FEATURES * action
    added_queue_delay = state[start + 6]
    total_delay = state[start + 7]
    return float(-(total_delay + added_queue_delay) / 1000.0)


def estimate_layer_delays(simulator, task, node):
    """Estimate insertion costs using the queue before assignment."""
    cached = set(node.cached_layers)
    queued = {entry[0] for entry in node.downloads}
    rates = {}

    def rate(layer_id):
        if layer_id not in rates:
            rates[layer_id] = simulator.layer_rate(node.server_id, layer_id)
        return rates[layer_id]

    new_time = shared_time = 0.0
    cached_size = queued_size = new_size = 0
    needed_queued = set()
    for layer_id in simulator.images[task.image_id]:
        size = simulator.layer_sizes[layer_id]
        if layer_id in cached:
            cached_size += size
        elif layer_id in queued:
            shared_time += float(size) / float(rate(layer_id))
            needed_queued.add(layer_id)
            queued_size += size
        else:
            new_time += float(size) / float(rate(layer_id))
            new_size += size
    own_estimate = new_time + shared_time

    estimates = {}
    finish_times = {}
    durations = []
    elapsed = 0.0
    for layer_id, remaining, waiters in node.downloads:
        duration = float(remaining) / float(rate(layer_id))
        durations.append(duration)
        elapsed += duration
        for task_id in waiters:
            estimates[task_id] = estimates.get(task_id, 0.0) + duration
            finish_times[task_id] = elapsed

    queue_delay = 0.0
    passed_required = 0
    insertion = len(node.downloads)
    for index, (layer_id, _, waiters) in enumerate(node.downloads):
        must_wait = passed_required < len(needed_queued)
        faster_task = any(estimates[task_id] <= own_estimate for task_id in waiters)
        if not (must_wait or faster_task):
            insertion = index
            break
        queue_delay += durations[index]
        if layer_id in needed_queued:
            passed_required += 1

    delayed_tasks = {task_id for _, _, waiters in node.downloads[insertion:] for task_id in waiters}
    image_delay = queue_delay + new_time
    added_delay = new_time * len(delayed_tasks)
    queue_total = sum(finish_times.values()) + (image_delay + added_delay)
    return (
        new_time,
        image_delay,
        queue_total,
        added_delay,
        queued_size / MIB,
        cached_size / MIB,
        new_size / MIB,
    )


def observation(simulator, task):
    """Return the four task features followed by nine features per node."""
    ingress = simulator.nodes[task.nearest_server_id - 1]
    features = [
        float(task.input_data_size) / MIB,
        float(task.workload) / 1e9,
        float(ingress.access_rate) / MIB,
        sum(simulator.layer_sizes[lid] for lid in simulator.images[task.image_id]) / MIB,
    ]
    access_delay = float(task.input_data_size) / max(1e-6, float(ingress.access_rate))
    for node in simulator.nodes:
        rate = float(node.compute_rate)
        execution = float(task.workload) / max(1e-6, rate)

        running = len(node.running_tasks)
        computation_wait = 0.0
        if running >= node.max_containers:
            remaining_work = dict(node.running_tasks)
            pending_work = 0.0
            for task_id in node.pending_tasks:
                pending_work += remaining_work.get(task_id, simulator.tasks[task_id - 1].workload)
            computation_wait = pending_work / max(1e-6, float(node.max_containers) * rate)

        forwarding_delay = 0.0
        ingress_link = 10_000.0
        if node.server_id != ingress.server_id:
            link_rate = float(simulator.bandwidth[node.server_id - 1, ingress.server_id - 1])
            forwarding_delay = float(task.input_data_size) / max(1e-6, link_rate)
            ingress_link = link_rate / MIB
        input_delay = round(access_delay + forwarding_delay, PRECISION)
        new_time, image_delay, queue_total, added_delay, queued_size, cached_size, new_size = estimate_layer_delays(
            simulator, task, node
        )
        repository_rate = float(simulator.bandwidth[node.server_id - 1, len(simulator.nodes)]) / MIB
        resource_features = np.array(
            [
                np.log1p(queued_size),
                np.log1p(cached_size),
                np.log1p(new_size),
                np.log1p(float(running)),
                np.log1p(float(node.max_containers)),
                np.log1p(float(node.cache_size) / GIB),
                np.log1p(repository_rate),
                np.log1p(ingress_link),
            ],
            dtype=np.float32,
        )
        total = max(image_delay, computation_wait, input_delay) + execution
        features.extend(
            [
                execution,
                computation_wait,
                input_delay,
                new_time,
                image_delay,
                queue_total / 1000.0,
                added_delay,
                total,
                np.dot(simulator.feature_weights, resource_features),
            ]
        )
    observation = np.array(features, dtype=np.float32)
    return np.nan_to_num(observation) if np.isnan(observation).any() else observation
