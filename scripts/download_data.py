"""Download the data for eval groups or individual datasets.

    python3 scripts/download_data.py single_image,video --n_procs 8
    python3 scripts/download_data.py chart_qa,pixmo_cap

Targets are comma-separated groups from `launch_scripts/eval_molmo3.py` or `launch_scripts/eval_er.py`
(see `--list`), `all` for every eval group, or any name `get_dataset_config_by_name` accepts.
"""
import argparse
import logging
import sys
import time
from os.path import abspath, dirname

sys.path.insert(0, dirname(dirname(abspath(__file__))))

from olmo.data.get_dataset import get_dataset_config_by_name  # noqa: E402
from olmo.util import prepare_cli_environment  # noqa: E402


def eval_groups():
    from launch_scripts import eval_er, eval_molmo3
    groups = {k: list(v) for k, v in eval_molmo3.TASK_GROUPS.items()}
    for name in ["safety", "omni3d"]:
        groups[name] = eval_molmo3.get_tasks(name)
    groups.update({k: list(v) for k, v in eval_er.TASK_GROUPS.items() if k != "all"})
    groups["all"] = [task for tasks in groups.values() for task in tasks]
    return groups


def resolve(targets):
    """Dataset configs for `targets`, one per config class since `download` is per class"""
    groups = eval_groups()
    configs = {}
    for target in targets:
        for task in groups.get(target, [target]):
            cfg = task[0] if isinstance(task, tuple) else get_dataset_config_by_name(task.split(":")[0])
            configs.setdefault(type(cfg), cfg)
    return list(configs.values())


def main():
    parser = argparse.ArgumentParser(prog="Download Molmo datasets")
    parser.add_argument("targets", nargs="?", default="all",
                        help="Comma-separated eval groups or dataset names")
    parser.add_argument("--n_procs", type=int, default=1, help="Processes to download with")
    parser.add_argument("--ignore_errors", action="store_true",
                        help="Log datasets that fail to download and continue with the rest")
    parser.add_argument("--list", action="store_true", help="List the groups and exit")
    args = parser.parse_args()
    prepare_cli_environment()

    if args.list:
        for name, tasks in eval_groups().items():
            print(f"{name}: {', '.join(t if isinstance(t, str) else type(t[0]).__name__ for t in tasks)}")
        return

    configs = resolve(args.targets.split(","))
    failed = []
    for ix, cfg in enumerate(configs):
        name = type(cfg).__name__
        t0 = time.perf_counter()
        logging.info(f"Downloading {name} ({ix+1}/{len(configs)})")
        try:
            cfg.download(n_procs=args.n_procs)
        except NotImplementedError:
            logging.info(f"{name} has no download step")
            continue
        except Exception as e:
            if not args.ignore_errors:
                raise
            logging.warning(f"Error downloading {name}: {e}")
            failed.append(name)
            continue
        logging.info(f"Done with {name} in {time.perf_counter()-t0:0.1f} seconds")
    if failed:
        logging.warning(f"Failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
