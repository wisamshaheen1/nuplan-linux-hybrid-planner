import os
from pathlib import Path
import gc
import torch
from hydra import initialize, compose
from omegaconf import OmegaConf

from nuplan.planning.script.run_simulation import main as simulate_main

# Optional imports if you want to verify DB loading
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder import NuPlanScenarioBuilder
from nuplan.planning.script.builders.scenario_building_builder import build_scenario_builder
from nuplan.planning.utils.multithreading.worker_sequential import Sequential

# Setup paths (Linux-compatible)
base_path = Path.home() / "nuplan"
os.environ.update({
    'NUPLAN_DATA_ROOT': str(base_path / "dataset"),
    'NUPLAN_EXP_ROOT': str(base_path / "exp"),
    'NUPLAN_DB_FILES': str(base_path / "dataset<REDACTED>
    'NUPLAN_MAPS_ROOT': str(base_path / "dataset<REDACTED>
    'NUPLAN_MAP_VERSION': "nuplan-maps-v1.0",
})

# Collect DB files to verify
db_list = list((base_path / "dataset<REDACTED>
db_paths = [str(p) for p in db_list]
print(f"Found {len(db_paths)} database files.")

# Free GPU memory
gc.collect()
torch.cuda.empty_cache()

if __name__ == "__main__":
    with initialize(config_path="nuplan<REDACTED>
        cfg = compose(config_name="default_simulation", overrides=[
            "planner=hybrid_planner",
            "scenario_builder=nuplan_mini",

            # Scenario selection
            'scenario_filter=Lane_changing_scenarios',

            # Output and experiment info
            "job_name=ddpg_simulation",
            "experiment_name=straight_ddpg_closed_loop_lane_change",


            # Use your trained model checkpoint here (example path below)
            # f"+model_path={base_path}<REDACTED>

            # Worker and simulation settings
            #"worker=sequential",
            "worker=ray_distributed",
            "ego_controller=perfect_tracking_controller",
            "observation=box_observation",

            # Output config for nuBoard and metrics
            "+output_to_nuboard=true",
            "+log_to_file=true",
            "+metric_aggregator=closed_loop_reactive_agents_weighted_average",
            "+metric_callbacks=default_metric_callbacks",
            "+metric_save_path=${output_dir}<REDACTED>
            "+nuboard_save_path=${output_dir}<REDACTED>

            # Optionally override threading (disabled here)
            #"worker._target_=nuplan.planning.utils.multithreading.worker_parallel.SingleMachineParallelExecutor"
            #"+worker.use_process_pool=true",
            #"+worker.max_workers=4",
        ])

        # Simulation config
        #cfg.distributed_mode = "SINGLE_NODE"
        #cfg.disable_callback_parallelization = True
        print(OmegaConf.to_yaml(cfg))

        # Run simulation
        simulate_main(cfg)
