#!/usr/bin/env python3
"""Hydra entry point for EchoAvatar Body-Part Motion RL (GRPO / PPO) training via `verl`."""

import os
import sys

RL_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(RL_DIR, ".."))
VERL_DIR = os.path.join(PROJECT_ROOT, "verl")

for p in (RL_DIR, PROJECT_ROOT, VERL_DIR):
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)

os.environ.setdefault("ECHOAVATAR_RL_DIR", RL_DIR)
os.environ.setdefault("ECHOAVATAR_GRPO_DIR", RL_DIR)
existing_pythonpath = os.environ.get("PYTHONPATH", "")
extra_paths = f"{VERL_DIR}:{PROJECT_ROOT}:{RL_DIR}"
os.environ["PYTHONPATH"] = f"{extra_paths}:{existing_pythonpath}" if existing_pythonpath else extra_paths

import hydra
import ray
from omegaconf import OmegaConf, open_dict
from verl.trainer.main_ppo import TaskRunner, run_ppo


@hydra.main(config_path="pkg://verl.trainer.config", config_name="ppo_trainer", version_base=None)
def main(config):
    nb_code = int(os.environ.get("MOTION_NB_CODE", 512))
    use_motion_rvq_num = int(os.environ.get("MOTION_RVQ_NUM", 6))
    motion_vocab_start_index = int(os.environ.get("MOTION_VOCAB_START_INDEX", 156690))
    reward_fn_gpu_fraction = float(os.environ.get("REWARD_FN_GPU_FRACTION", "1.0"))

    print("=" * 70)
    print(f"EchoAvatar Motion RL Training ({config.algorithm.adv_estimator})")
    print(f"  - MOTION_NB_CODE: {nb_code}")
    print(f"  - MOTION_RVQ_NUM: {use_motion_rvq_num} (total={use_motion_rvq_num * 3})")
    print(f"  - MOTION_VOCAB_START_INDEX: {motion_vocab_start_index}")
    print(f"  - REWARD_FN_GPU_FRACTION: {reward_fn_gpu_fraction}")
    print("=" * 70)

    propagated_env = {
        "ECHOAVATAR_RL_DIR": RL_DIR,
        "ECHOAVATAR_GRPO_DIR": RL_DIR,
        "PYTHONPATH": os.environ["PYTHONPATH"],
        "MOTION_NB_CODE": str(nb_code),
        "MOTION_RVQ_NUM": str(use_motion_rvq_num),
        "MOTION_VOCAB_START_INDEX": str(motion_vocab_start_index),
        "MOTION_ENABLE_CYCLIC_PROCESSOR_BP": os.environ.get("MOTION_ENABLE_CYCLIC_PROCESSOR_BP", "1"),
    }
    for opt_key in ("MOTION_DIM_POSE", "MOTION_MEAN_STD_PATH", "MOTION_META_INFO_PATH"):
        if opt_key in os.environ:
            propagated_env[opt_key] = os.environ[opt_key]

    with open_dict(config):
        ray_init = config.ray_kwargs.setdefault("ray_init", OmegaConf.create({}))
        runtime_env = ray_init.setdefault("runtime_env", OmegaConf.create({}))
        env_vars = runtime_env.setdefault("env_vars", OmegaConf.create({}))
        for k, v in propagated_env.items():
            if k not in env_vars:
                env_vars[k] = v

    task_runner_class = ray.remote(num_cpus=1, num_gpus=reward_fn_gpu_fraction)(TaskRunner)
    run_ppo(config, task_runner_class=task_runner_class)


if __name__ == "__main__":
    main()
