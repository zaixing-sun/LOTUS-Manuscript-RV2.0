#!/usr/bin/env python3
"""Run LOTUS on an archived workload using the corresponding A2C policy."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from lotus import InfeasibleArrival, Lotus
from lotus_data import DATA_DIR
import torch


def save_result(path, result):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(result, stream, allow_nan=False, separators=(",", ":"))
            stream.write("\n")
            stream.close()
            os.link(temporary, path)
        finally:
            temporary.unlink()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "workload",
        nargs="?",
        type=Path,
        default=DATA_DIR / "workloads/zipf-3000-8e-4c",
        help="Directory containing network.json, servers.json and tasks.json or tasks.json.gz",
    )
    parser.add_argument("--output", type=Path, help="Save the summary and task records in a new JSON file")
    parser.add_argument("--checkpoint", type=Path, help="A2C checkpoint trained for the workload's topology")
    args = parser.parse_args()

    torch.set_num_threads(1)
    simulator = Lotus(args.workload, args.checkpoint)
    try:
        summary = simulator.run()
    except InfeasibleArrival as error:
        summary = {"status": "infeasible", "first_infeasible_arrival": error.details}
    if args.output:
        result = {"summary": summary}
        if summary["status"] == "ok":
            result["tasks"] = simulator.task_records()
        save_result(args.output, result)
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0 if summary["status"] == "ok" else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, KeyError, ValueError, RuntimeError) as error:
        raise SystemExit(str(error)) from error
