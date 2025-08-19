import os
from pathlib import Path
from hydra import initialize, compose
from omegaconf import OmegaConf

from nuplan.planning.script.run_simulation import main as simulation_main

base_path = Path("<REDACTED>")
os.environ.update({
    'NUPLAN_DATA_ROOT': str(base_path / "dataset"),
    'NUPLAN_EXP_ROOT': str(base_path / "exp"),
    'NUPLAN_DB_FILES': str(base_path / "dataset<REDACTED>
    'NUPLAN_MAPS_ROOT': str(base_path / "dataset<REDACTED>
    'DDPG_CKPT_PATH': str(base_path / "exp<REDACTED>
    'NUPLAN_MAP_VERSION': "nuplan-maps-v1.0",
})
for key in os.environ:
    if "NUPLAN_" in key:
        os.environ[key] = os.environ[key].replace("\\", "<REDACTED>

if __name__ == "__main__":
    with initialize(config_path="nuplan<REDACTED>
        cfg = compose(config_name="default_simulation" , overrides=[
            "planner=ddpg_env_planner",
            "model=ddpg_env_model",
            "scenario_filter=Lane_changing_scenarios",
            "observation=box_observation",
            "ego_controller=perfect_tracking_controller",
            "output_dir=ddpg_rl_sim_output",
            "+use_nuboard=true",
            "+nuboard_dir=ddpg_nuboard_logs",
            "+py_func=simulate",
            "job_name=simulate_ddpg_rl",
            "worker=ray_distributed",
            "worker.use_distributed=true",
            # "+step_time = None",
            "+output_to_nuboard=true",
            "+log_to_file=true",
            "+metric_aggregator=closed_loop_reactive_agents_weighted_average",
            "+metric_callbacks=default_metric_callbacks",
            "+metric_save_path=${output_dir}<REDACTED>
            "+nuboard_save_path=${output_dir}<REDACTED>
            "+checkpoint_path=<REDACTED>"
        ])
        simulation_main(cfg)
        print(OmegaConf.to_yaml(cfg))
