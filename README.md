# LOTUS

This package implements the training and scheduling stages of *LOTUS: A Layer-Oriented Task Unified Scheduling Algorithm for Latency Optimization in MEC* (RV2.0). The layer-aware task offloading algorithm (LATOA) uses advantage actor-critic (A2C) to learn an execution-node policy. At evaluation time, LATOA applies the trained policy at each task arrival. Dual-stage collaborative layer sequencing (DCLS) then reorders the selected node's layer download queue.

## Installation

The RV2.0 experiments used Python 3.7.16 and PyTorch 1.13.1+cu117 on Linux. LOTUS runs inference on the CPU. Activate the original Conda environment to run the examples directly. In a fresh Python 3.7.16 environment, install the pinned Python dependencies.

```bash
python -m pip install -r requirements.txt
```

To reproduce the original Linux PyTorch build in a fresh environment, install its CUDA 11.7 wheel before running the command above. [PyTorch 1.13.1 installation instructions](https://pytorch.org/get-started/previous-versions/#v1131)

```bash
python -m pip install "torch==1.13.1+cu117" --extra-index-url https://download.pytorch.org/whl/cu117
```

## Run an example

```bash
python run_lotus.py
```

The default workload contains 3,000 tasks with Zipf image requests, eight edge nodes, and four cloud nodes. The program prints latency totals and other run statistics in seconds and bytes. Use `--output` to save the summary and task records in a new JSON file.

For the default workload and the bundled checkpoint, the RV2.0 archive records `total_completion_s = 349492.3400` and `total_image_download_s = 193095.5129`.

```bash
python run_lotus.py data/workloads/uniform-3000-8e-4c --output uniform-result.json
python run_lotus.py data/workloads/zipf-3000-14e-4c
```

## Train LATOA

The following command trains the policy from scratch for eight edge nodes and four cloud nodes. By default, it uses the training settings in Section V-A, including 4,000,000 timesteps and 3,000 Zipf requests per episode. The new directory contains `model.zip` and `progress.csv`.

```bash
python train_latoa.py --output latoa-8e-4c
python run_lotus.py --checkpoint latoa-8e-4c/model.zip
```

Use `--edge-nodes` and `--cloud-nodes` to train for another topology. Use a workload with the matching topology at evaluation time. The training entry point also accepts `--seed` for repeat runs. The archived checkpoints do not record the training seed.

The Gymnasium environment generates tasks and initial node configurations at each reset using the training distribution. It uses the pre-assignment delay estimates for the reward in Section IV-A and returns zero on the terminal transition. During training, the simulator executes the sampled node action and follows the original cache-eviction accounting, which counts required layers per task in the eviction demand. During evaluation, LOTUS selects the most probable feasible action and checks capacity using distinct layers as described in Section III.

For a quick check of the training entry point, use two rollouts and shorter episodes.

```bash
python train_latoa.py --steps 128 --tasks 32 --seed 42 --device cpu --output latoa-smoke
```

## Code and data

- `latoa.py` constructs the observation in Section IV-A, computes the reward used in training, and selects a feasible node at evaluation time.
- `dcls.py` implements macro layer sequencing in `rank_tasks` and micro layer sequencing in `sequence_layers` as described in Section IV-B.
- `latoa_env.py` samples the training workload and provides the Gymnasium transitions. `train_latoa.py` runs the A2C training procedure in Section IV-A.
- `lotus.py` contains the cache, download, and execution simulator in Section III and connects LATOA and DCLS for evaluation.
- `data/images.json` and `data/layers.json` contain the 1,000 images and 3,682 layers from the curated image metadata described in Section V-A. The source collection is described by S. Fu, R. Mittal, L. Zhang, and S. Ratnasamy in “Fast and Efficient Container Startup at the Edge via Dependency Scheduling,” HotEdge 2020.
- `data/workloads/` contains three RV2.0 workload and initial node pairs. Each example includes the task arrivals, the empty-cache node configuration, and the corresponding link rates. Workload JSON is gzip-compressed.
- `models/` contains the 14 topology-specific A2C checkpoints. Model filenames give the number of edge and cloud nodes. The two 8-edge, 4-cloud examples share one checkpoint. The release archives preserve the saved parameters and replace the serialized learning-rate functions, which contain training-machine paths, with inference placeholders. The source and release SHA-256 checksums are recorded in `models/sha256.json`.

To replay another archived workload, pass the directory containing `network.json`, `servers.json`, and `tasks.json` or `tasks.json.gz`. Use the bundled examples as file format references. Supply `--checkpoint` to use a trained model for a topology outside the bundled set. In the archive, `CPU_frequency` gives workload in Gcycles for a task and the per-container rate in Gcycles/s for a node.
