#!/usr/bin/env python
# coding: utf-8

# Must run before importing modules that load mujoco/brax.
import runtime_env_setup  # noqa: F401

from configs import build_config, initialize_runtime
from model_builder import build_model_and_env
from train import run_training


def main() -> None:
    runtime = initialize_runtime()
    bundle = build_config(runtime)
    build = build_model_and_env(bundle, smoke_test=runtime.smoke_test)
    result = run_training(bundle, build, runtime)
    if result.output_folder:
        print(f"Run complete. Output folder: {result.output_folder}")


if __name__ == "__main__":
    main()
