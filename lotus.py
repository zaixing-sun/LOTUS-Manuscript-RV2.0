"""LOTUS simulator and nominal evaluation replay for RV2.0."""

import math

import numpy as np

import dcls
import latoa
from latoa import load_policy
from lotus_data import PRECISION, bandwidth_matrix, load_catalog, load_workload


FINAL_DRAIN_SECONDS = 100_000
TRACE_FIELDS = (
    "task_id",
    "arrival_time",
    "image_id",
    "nearest_server_id",
    "offloading_server_id",
    "task_finish_time",
    "total_latency",
    "layer_download_time",
    "image_match",
    "layer_download_queue_time",
    "first_trans_latency",
    "second_trans_latency",
    "ready_to_execution_time",
    "queuing_latency",
    "execution_latency",
)


class InfeasibleArrival(Exception):
    def __init__(self, task, required_bytes):
        super().__init__(f"No feasible execution node for task {task.task_id}")
        self.details = {
            "task_id": task.task_id,
            "arrival_s": task.arrival_time,
            "required_and_capacity_bytes": required_bytes,
        }


class Simulator:
    def __init__(self, network, tasks, nodes, images, layer_sizes, *, training=False):
        self.network = network
        self.tasks = tasks
        self.nodes = nodes
        self.images = images
        self.layer_sizes = layer_sizes
        self.training = training
        self.bandwidth = bandwidth_matrix(self.network)
        self.cached_at = {layer_id: [] for layer_id in self.layer_sizes}
        self.feature_weights = np.random.RandomState(42).randn(8) * 0.1
        self.evicted_layers = 0

    def layer_rate(self, server_id, layer_id):
        """Use the repository rate or, for an edge node, a faster cached peer."""
        rates = self.bandwidth[server_id - 1]
        repository_rate = rates[len(self.nodes)]
        cached_nodes = self.cached_at[layer_id]
        if server_id > self.network.edge_nodes or not cached_nodes:
            return repository_rate
        return max(repository_rate, np.max(rates[[node_id - 1 for node_id in cached_nodes]]))

    def protected_layers(self, node, task):
        """Collect distinct layers needed by unfinished tasks and the arriving task."""
        protected = set(self.images[task.image_id])
        for task_id in node.pending_tasks:
            protected.update(self.images[self.tasks[task_id - 1].image_id])
        return protected

    def observation(self, task):
        return latoa.observation(self, task)

    def sequence_downloads(self, node):
        ranks = dcls.rank_tasks(node.downloads, lambda layer_id: self.layer_rate(node.server_id, layer_id))
        dcls.sequence_layers(node.downloads, ranks, self.cached_at)

    def evict_layers(self, task, node):
        """Evict unused layers in cache insertion order."""
        protected = self.protected_layers(node, task)
        if self.training:
            # The original training environment counted required layers per task
            # when computing how many bytes to evict.
            required = sum(self.layer_sizes[lid] for lid in self.images[task.image_id])
            for task_id in node.pending_tasks:
                required += sum(self.layer_sizes[lid] for lid in self.images[self.tasks[task_id - 1].image_id])
            reserved = required + sum(self.layer_sizes[lid] for lid in node.cached_layers if lid not in protected)
        else:
            reserved = sum(self.layer_sizes[lid] for lid in protected.union(node.cached_layers))
        if reserved <= node.cache_size:
            return

        evicted = set()
        for layer_id in node.cached_layers:
            if layer_id in protected:
                continue
            evicted.add(layer_id)
            self.cached_at[layer_id].remove(node.server_id)
            reserved -= self.layer_sizes[layer_id]
            if reserved <= node.cache_size:
                break
        node.cached_layers = [layer_id for layer_id in node.cached_layers if layer_id not in evicted]
        self.evicted_layers += len(evicted)

    def assign(self, task, server_id):
        task.offloading_server_id = server_id
        node = self.nodes[server_id - 1]
        self.evict_layers(task, node)

        ingress = self.nodes[task.nearest_server_id - 1]
        task.first_trans_latency = round(float(task.input_data_size) / float(ingress.access_rate), PRECISION)
        if node.server_id != ingress.server_id:
            rate = self.bandwidth[node.server_id - 1, ingress.server_id - 1]
            task.second_trans_latency = round(float(task.input_data_size) / float(rate), PRECISION)
        task.arrival_to_server_time = round(
            task.arrival_time + task.first_trans_latency + task.second_trans_latency, PRECISION
        )

        queued = {layer_id: waiters for layer_id, _, waiters in node.downloads}
        waits_for_download = False
        for layer_id in self.images[task.image_id]:
            if layer_id in queued:
                queued[layer_id].append(task.task_id)
                waits_for_download = True
            elif layer_id not in node.cached_layers:
                node.downloads.append((layer_id, self.layer_sizes[layer_id], [task.task_id]))
                waits_for_download = True
        self.sequence_downloads(node)

        if not self.training:
            reserved = set(node.cached_layers).union(layer[0] for layer in node.downloads)
            if sum(self.layer_sizes[lid] for lid in reserved) > node.cache_size:
                raise RuntimeError(f"Reserved cache capacity exceeded on node {node.server_id}")
        if not waits_for_download:
            task.image_match = True
            task.ready_to_execution_time = task.arrival_to_server_time
            node.waiting_tasks.append(task.task_id)
        node.pending_tasks.append(task.task_id)

    def advance_downloads(self, node, start, duration, *, step_end=None):
        if step_end is None:
            step_end = start + duration
        remaining_time = duration
        while node.downloads and (not self.training or remaining_time > 0):
            layer_id, remaining_size, waiters = node.downloads[0]
            rate = self.layer_rate(node.server_id, layer_id)
            download_time = round(float(remaining_size) / float(rate), PRECISION)
            if download_time > remaining_time:
                node.downloads[0] = (layer_id, remaining_size - int(remaining_time * rate), waiters)
                for task_id in waiters:
                    task = self.tasks[task_id - 1]
                    task.needed_layer_download_time = round(
                        task.needed_layer_download_time + remaining_time, PRECISION
                    )
                break

            remaining_time = round(remaining_time - download_time, PRECISION)
            self.cached_at[layer_id].append(node.server_id)
            node.downloaded_layer_bytes += self.layer_sizes[layer_id]
            node.cached_layers.append(layer_id)
            del node.downloads[0]
            for task_id in waiters:
                task = self.tasks[task_id - 1]
                task.needed_layer_download_time = round(task.needed_layer_download_time + download_time, PRECISION)
                if any(task_id in queued_waiters for _, _, queued_waiters in node.downloads):
                    continue
                node.waiting_tasks.append(task_id)
                task.layer_download_completed_time = round(step_end - remaining_time, PRECISION)
                elapsed_since_arrival = task.layer_download_completed_time - task.arrival_time
                if self.training:
                    task.layer_download_time = task.needed_layer_download_time
                else:
                    elapsed_since_arrival = round(elapsed_since_arrival, PRECISION)
                    task.layer_download_time = elapsed_since_arrival
                task.layer_download_queue_time = round(
                    elapsed_since_arrival - task.needed_layer_download_time, PRECISION
                )
                task.ready_to_execution_time = round(
                    max(task.layer_download_completed_time, task.arrival_to_server_time), PRECISION
                )

    def advance_computation(self, node, start, duration):
        free_slots = node.max_containers - len(node.running_tasks)
        if free_slots > 0:
            ready = [
                self.tasks[task_id - 1]
                for task_id in node.waiting_tasks
                if self.tasks[task_id - 1].ready_to_execution_time <= start
            ]
            ready.sort(key=lambda task: task.ready_to_execution_time)
            for task in ready[:free_slots]:
                node.running_tasks.append((task.task_id, task.workload))
                task.begin_to_execution_time = round(start, PRECISION)
                node.waiting_tasks.remove(task.task_id)

        # Each running container processes work at the fixed per-container rate.
        available_work = round(float(node.compute_rate) * duration, PRECISION)
        unfinished = []
        for task_id, remaining in node.running_tasks:
            if remaining > available_work:
                unfinished.append((task_id, round(remaining - available_work, PRECISION)))
                continue
            task = self.tasks[task_id - 1]
            time_to_finish = float(remaining) / float(node.compute_rate)
            if self.training:
                time_to_finish = round(time_to_finish, PRECISION)
            task.task_finish_time = round(start + time_to_finish, PRECISION)
            task.execution_latency = round(task.task_finish_time - task.begin_to_execution_time, PRECISION)
            task.total_latency = round(task.task_finish_time - task.arrival_time, PRECISION)
            task.queuing_latency = round(task.begin_to_execution_time - task.ready_to_execution_time, PRECISION)
            task.compute_latency = task.execution_latency
            if not self.training:
                task.compute_latency += task.queuing_latency
            node.pending_tasks.remove(task_id)
        node.running_tasks = unfinished

    def advance_to_next_arrival(self, index):
        start = self.tasks[index].arrival_time
        if index + 1 < len(self.tasks):
            end = self.tasks[index + 1].arrival_time
        else:
            end = start + FINAL_DRAIN_SECONDS
            if not self.training:
                end = round(end, PRECISION)

        while start < end:
            if not any(node.downloads or node.running_tasks or node.waiting_tasks for node in self.nodes):
                break
            next_time = min(math.ceil(start + 0.000001), end)
            duration = round(next_time - start, PRECISION)
            download_step_end = next_time if self.training else None
            for node in self.nodes:
                self.advance_downloads(node, start, duration, step_end=download_step_end)
                self.advance_computation(node, start, duration)
            start = next_time


class Lotus(Simulator):
    def __init__(self, workload, checkpoint=None):
        images, layer_sizes = load_catalog()
        network, tasks, nodes = load_workload(workload, images)
        super().__init__(network, tasks, nodes, images, layer_sizes)
        self.policy = load_policy(network, checkpoint)
        self.changed_actions = 0

    def select_node(self, task):
        """Screen execution nodes using the distinct-layer capacity constraint."""
        demand = [
            (
                node.server_id,
                sum(self.layer_sizes[lid] for lid in self.protected_layers(node, task)),
                node.cache_size,
            )
            for node in self.nodes
        ]
        eligible = [server_id for server_id, required, capacity in demand if required <= capacity]
        if not eligible:
            raise InfeasibleArrival(task, demand)
        selected, preferred = latoa.select_node(self.policy, self.observation(task), eligible)
        self.changed_actions += selected != preferred
        return selected

    def assign(self, task, server_id=None):
        if server_id is None:
            server_id = self.select_node(task)
        super().assign(task, server_id)

    def run(self):
        for index, task in enumerate(self.tasks):
            self.assign(task)
            self.advance_to_next_arrival(index)

        if any(not task.task_finish_time or task.task_finish_time < task.arrival_time for task in self.tasks):
            raise RuntimeError("The workload has unfinished tasks")
        if any(
            node.pending_tasks or node.downloads or node.running_tasks or node.waiting_tasks for node in self.nodes
        ):
            raise RuntimeError("A node still has unfinished work")

        return {
            "status": "ok",
            "task_count": len(self.tasks),
            "total_completion_s": round(math.fsum(task.total_latency for task in self.tasks), PRECISION),
            "total_image_download_s": round(math.fsum(task.layer_download_time for task in self.tasks), PRECISION),
            "total_layer_queue_s": round(
                math.fsum(task.layer_download_queue_time for task in self.tasks), PRECISION
            ),
            "total_input_transfer_s": round(
                math.fsum(task.first_trans_latency + task.second_trans_latency for task in self.tasks), PRECISION
            ),
            "total_time_to_readiness_s": round(
                math.fsum(task.ready_to_execution_time - task.arrival_time for task in self.tasks), PRECISION
            ),
            "total_computation_s": round(math.fsum(task.compute_latency for task in self.tasks), PRECISION),
            "total_execution_queue_s": round(math.fsum(task.queuing_latency for task in self.tasks), PRECISION),
            "tasks_without_layer_download": sum(task.image_match for task in self.tasks),
            "tasks_assigned_to_cloud": sum(
                task.offloading_server_id > self.network.edge_nodes for task in self.tasks
            ),
            "downloaded_layer_bytes": sum(node.downloaded_layer_bytes for node in self.nodes),
            "evicted_layers": self.evicted_layers,
            "a2c_actions_changed_by_feasibility": self.changed_actions,
        }

    def task_records(self):
        return {
            "columns": TRACE_FIELDS,
            "rows": [[getattr(task, field) for field in TRACE_FIELDS] for task in self.tasks],
        }
