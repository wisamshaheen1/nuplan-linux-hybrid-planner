from omegaconf import DictConfig
from typing import List
from nuplan.planning.training.preprocessing.feature_builders.abstract_feature_builder import AbstractFeatureBuilder


def build_feature_builders(cfg: DictConfig) -> List[AbstractFeatureBuilder]:
    """
    Builds feature builders from config.
    :param cfg: Configuration for feature builders
    :return: List of feature builders
    """
    feature_builders = []

    for builder_cfg in cfg:
        builder_type = builder_cfg.builder_name
        if builder_type == "enhanced_raster":
            from nuplan.planning.training.preprocessing.feature_builders.enhanced_raster_feature_builder import EnhancedRasterFeatureBuilder
            feature_builders.append(EnhancedRasterFeatureBuilder(**builder_cfg.params))
        elif builder_type == "raster":
            from nuplan.planning.training.preprocessing.feature_builders.raster_feature_builder import RasterFeatureBuilder
            feature_builders.append(RasterFeatureBuilder(**builder_cfg.params))
        # Add other feature builders as needed

    return feature_builders


