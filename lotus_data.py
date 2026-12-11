"""Archived workloads, topology, and image-layer metadata for LOTUS."""

from dataclasses import dataclass, field
import gzip
import json
import math
from pathlib import Path

import numpy as np


DATA_DIR = Path(__file__).resolve().parent / "data"
MIB = 1024**2
GIB = 1024**3
PRECISION = 4


@dataclass(frozen=True)
class Network:
    edge_nodes: int
    cloud_nodes: int
    edge_configuration: str
    edge_to_edge_mib_s: int
    edge_to_cloud_mib_s: int
    cloud_to_cloud_mib_s: int
    edge_to_registry_mib_s: int
    cloud_to_registry_mib_s: int


@dataclass
class Task:
    task_id: int
    arrival_time: float
    image_id: int
    input_data_size: int
    workload: float  # Gcycles, stored as CPU_frequency in the task archive
    nearest_server_id: int
    offloading_server_id: int = 0
    arrival_to_server_time: float = 0.0
    first_trans_latency: float = 0.0
    second_trans_latency: float = 0.0
    layer_download_completed_time: float = 0.0
    layer_download_time: float = 0.0
    layer_download_queue_time: float = 0.0
    needed_layer_download_time: float = 0.0
    image_match: bool = False
    ready_to_execution_time: float = 0.0
    begin_to_execution_time: float = 0.0
    task_finish_time: float = 0.0
    total_latency: float = 0.0
    execution_latency: float = 0.0
    queuing_latency: float = 0.0
    compute_latency: float = 0.0


@dataclass
class Node:
    server_id: int
    max_containers: int
    access_rate: float  # bytes/s, stored as bandwidth in the node archive
    cache_size: int
    compute_rate: float  # Gcycles/s per container
    cached_layers: list = field(default_factory=list)
    downloads: list = field(default_factory=list)
    pending_tasks: list = field(default_factory=list)
    waiting_tasks: list = field(default_factory=list)
    running_tasks: list = field(default_factory=list)
    downloaded_layer_bytes: int = 0


def read_json(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def load_catalog():
    images = read_json(DATA_DIR / "images.json")
    layers = read_json(DATA_DIR / "layers.json")
    return (
        {row["id"]: row["layers"] for row in images},
        {row["id"]: row["size"] for row in layers},
    )


def load_workload(folder, images):
    network = Network(**read_json(folder / "network.json"))
    if network.edge_configuration not in ("homogeneous", "heterogeneous"):
        raise ValueError("edge_configuration must be homogeneous or heterogeneous")

    records = read_json(folder / "servers.json")
    node_count = network.edge_nodes + network.cloud_nodes
    if [row["server_id"] for row in records] != list(range(1, node_count + 1)):
        raise ValueError("Node IDs must be consecutive, with edge nodes first")
    nodes = []
    for row in records:
        if any(
            row.get(field)
            for field in (
                "cache_used",
                "layers",
                "layer_download_queue",
                "layer_receive_list",
                "container_waiting_to_execution_list",
                "container_running_list",
            )
        ):
            raise ValueError(f"Node {row['server_id']} has an occupied cache or queue")
        node = Node(
            row["server_id"], row["max_containers"], row["bandwidth"], row["cache_size"], row["CPU_frequency"]
        )
        if min(node.max_containers, node.access_rate, node.cache_size, node.compute_rate) <= 0:
            raise ValueError(f"Invalid resource capacity on node {node.server_id}")
        nodes.append(node)

    task_file = folder / "tasks.json"
    records = read_json(task_file if task_file.is_file() else task_file.with_suffix(".json.gz"))
    if not records:
        raise ValueError("The workload must contain at least one task")
    tasks = []
    previous_arrival = 0.0
    for index, row in enumerate(records, 1):
        task = Task(
            row["task_id"],
            row["arrival_time"],
            row["image_id"],
            row["input_data_size"],
            row["CPU_frequency"],
            row["nearest_server_id"],
        )
        if (
            task.task_id != index
            or not math.isfinite(task.arrival_time)
            or task.arrival_time < previous_arrival
            or row.get("offloading_server_id")
            or not 1 <= task.nearest_server_id <= network.edge_nodes
            or task.image_id not in images
            or min(task.input_data_size, task.workload) <= 0
        ):
            raise ValueError(f"Invalid initial task at index {index}")
        tasks.append(task)
        previous_arrival = task.arrival_time
    return network, tasks, nodes


def bandwidth_matrix(network):
    """Build the simulator's symmetric link matrix in bytes/s."""
    edge_count = network.edge_nodes
    node_count = edge_count + network.cloud_nodes
    rates = np.zeros((node_count + 1, node_count + 1), dtype=int)
    grid_width = math.ceil(math.sqrt(edge_count))

    for i in range(edge_count):
        for j in range(i + 1, edge_count):
            rate = network.edge_to_edge_mib_s
            if network.edge_configuration == "heterogeneous":
                distance = abs(i // grid_width - j // grid_width) + abs(i % grid_width - j % grid_width)
                rate = max(20, rate - (distance - 1) * 20)
            rates[i, j] = rates[j, i] = rate * MIB

    rates[:edge_count, edge_count:node_count] = network.edge_to_cloud_mib_s * MIB
    rates[edge_count:node_count, :edge_count] = network.edge_to_cloud_mib_s * MIB
    for i in range(edge_count, node_count):
        for j in range(i + 1, node_count):
            rates[i, j] = rates[j, i] = network.cloud_to_cloud_mib_s * MIB
    rates[:edge_count, node_count] = rates[node_count, :edge_count] = network.edge_to_registry_mib_s * MIB
    rates[edge_count:node_count, node_count] = rates[node_count, edge_count:node_count] = (
        network.cloud_to_registry_mib_s * MIB
    )
    return rates
