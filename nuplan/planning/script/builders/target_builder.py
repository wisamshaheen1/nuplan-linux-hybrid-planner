from omegaconf import DictConfig
from typing import List
from nuplan.planning.training.preprocessing.target_builders.abstract_target_builder import AbstractTargetBuilder


def build_target_builders(cfg: DictConfig) -> List[AbstractTargetBuilder]:
    """
    Builds target builders from config.
    :param cfg: Configuration for target builders
    :return: List of target builders
    """
    target_builders = []

    for builder_cfg in cfg:
        builder_type = builder_cfg.builder_name
        if builder_type == "ego_trajectory":
            from nuplan.planning.training.preprocessing.target_builders.ego_trajectory_target_builder import EgoTrajectoryTargetBuilder
            target_builders.append(EgoTrajectoryTargetBuilder(**builder_cfg.params))
        # Add other target builders as needed

    return target_builders
