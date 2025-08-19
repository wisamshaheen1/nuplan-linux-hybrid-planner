from omegaconf import DictConfig, OmegaConf
import hydra
import os
from pathlib import Path
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder import NuPlanScenarioBuilder
from nuplan.planning.scenario_builder.scenario_filter import ScenarioFilter
from nuplan.planning.script.builders.feature_builder import build_feature_builders
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from nuplan.planning.training.modeling.lightning_module_wrapper import LightningModuleWrapper
from nuplan.planning.script.builders.dataloader_builder import build_dataloader
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint

from nuplan.planning.training.modeling.models import TransformerDDPGWrapper
from nuplan.planning.training.preprocessing.target_builders.ego_trajectory_target_builder import \
    EgoTrajectoryTargetBuilder
from nuplan.planning.training.trainer.hybrid_lightning_module import HybridLightningModule
from nuplan.planning.training.training_expert_dataset import ExpertDataset
import torch
from hydra.utils import instantiate



base_path = Path.home() / "nuplan"
os.environ.update({
    'NUPLAN_DATA_ROOT': str(base_path / "dataset"),
    'NUPLAN_EXP_ROOT': str(base_path / "exp"),
    'NUPLAN_DB_FILES': str(base_path / "dataset<REDACTED>
    'NUPLAN_MAPS_ROOT': str(base_path / "dataset<REDACTED>
    'NUPLAN_MAP_VERSION': "nuplan-maps-v1.0",
    'PL_TORCH_DISTRIBUTED_BACKEND': 'gloo',
    'NUPLAN_SENSOR_DATA_ROOT': str(base_path / "dataset<REDACTED>
})

def load_and_instantiate_model(cfg: DictConfig) -> torch.nn.Module:
    """
    Load and instantiate model from NuPlan's config directory
    Args:
        cfg: The main hydra configuration
    Returns:
        Instantiated model
    """
    # Get absolute path to NuPlan's model config
    model_config_path = os.path.join(
        hydra.utils.get_original_cwd(),  # Gets the original working directory
        "nuplan<REDACTED>
    )

    # Load model-specific config
    model_config = OmegaConf.load(model_config_path)

    # Merge with any model config from main config
    if hasattr(cfg, 'model'):
        model_config = OmegaConf.merge(model_config, cfg.model)

    # Instantiate the model
    return instantiate(model_config)

@hydra.main(
    config_path="nuplan<REDACTED>
    config_name="default_training"
)
# @hydra.main(config_path="..<REDACTED> config_name="default_training")
def main(cfg: DictConfig) -> None:

    # Create checkpoint callback pointing to the current run directory
    checkpoint_callback = ModelCheckpoint(
        dirpath=os.getcwd(),  # Uses Hydra's output directory
        filename='best_model',
        monitor=f'val<REDACTED>
        mode='min',
        save_top_k=1
    )

    # Initialize trainer with checkpoint callback
    trainer = pl.Trainer(
        callbacks=[checkpoint_callback],
        **cfg.trainer
    )

    # Rest of your training code...
    # All outputs will automatically go to nuplan<REDACTED>

    # Print the output directory for reference
    print(f"All outputs saved to: {os.getcwd()}")

    # Initialize scenario builder
    model = load_and_instantiate_model(cfg)

    scenario_builder = NuPlanScenarioBuilder(
        data_root=cfg.data_root,
        map_root=cfg.map_root,
        db_files=cfg.db_files
    )

    # Get all scenarios
    # Create scenario filter for lane-changing scenarios
    scenario_filter = ScenarioFilter(
        scenario_types=[
            "changing_lane_to_right",
            "changing_lane_to_left",
            "changing_lane",
            "following_lane_with_lead",
            "following_lane_without_lead"
        ],
        scenario_tokens=None,
        log_names=None,
        map_names=None,
        num_scenarios_per_type=None,
        limit_total_scenarios=0.1,  # Use 10% of available scenarios
        timestamp_threshold_s=None,
        ego_displacement_minimum_m=None,
        ego_start_speed_threshold=None,
        ego_stop_speed_threshold=None,
        speed_noise_tolerance=None,
        expand_scenarios=False,
        remove_invalid_goals=False,
        shuffle=True
    )

    # Get filtered scenarios
    scenarios = scenario_builder.get_scenarios(scenario_filter)

    # Build feature builders
    feature_builders = build_feature_builders(cfg.feature_builders)

    # Build target builder
    target_builder = EgoTrajectoryTargetBuilder()

    # Initialize model
    model = TransformerDDPGWrapper(
        future_trajectory_sampling=TrajectorySampling(num_poses=12, time_horizon=6.0),
        feature_builders=feature_builders,
        target_builders=[target_builder],
        input_dim=256,
        num_heads=8,
        num_layers=4
    )

    # Create dataloaders
    train_loader = build_dataloader(
        scenarios=scenarios,
        split_ratio=cfg.split_ratio,
        feature_builders=feature_builders,
        target_builders=[target_builder],
        batch_size=cfg.training.batch_size,
        num_workers=cfg.training.num_workers,
        is_training=True
    )

    val_loader = build_dataloader(
        scenarios=scenarios,
        split_ratio=cfg.split_ratio,
        feature_builders=feature_builders,
        target_builders=[target_builder],
        batch_size=cfg.training.batch_size,
        num_workers=cfg.training.num_workers,
        is_training=False
    )

    # Wrap model for Lightning
    lightning_module = HybridLightningModule(
        model=model,
        expert_dataset=ExpertDataset(scenarios),
        training_metric=cfg.training_metric,  # Add this line
        lr=cfg.training.learning_rate,
        **cfg.training.hybrid_params
    )

    # Set up callbacks
    checkpoint_callback = ModelCheckpoint(
        monitor='val<REDACTED>
        dirpath='.<REDACTED>
        filename='model-{epoch:02d}-{val_loss:.2f}',
        save_top_k=3,
        mode='min'
    )

    # Initialize trainer
    trainer = pl.Trainer(
        max_epochs=cfg.training.max_epochs,
        gpus=1 if torch.cuda.is_available() else 0,
        callbacks=[checkpoint_callback],
        log_every_n_steps=10
    )

    # Run training
    trainer.fit(
        lightning_module,
        train_dataloaders=train_loader,
        val_dataloaders=val_loader
    )


if __name__ == '__main__':
    main()
