from nuplan.planning.training.preprocessing.feature_builders.raster_feature_builder import RasterFeatureBuilder
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateVector2D
from nuplan.planning.training.preprocessing.features.vector_set_map import VectorSetMap
import numpy as np
import numpy.typing as npt
import torch
from typing import List, Optional, Type, cast, Deque
from typing import Dict


class EnhancedRasterFeatureBuilder(RasterFeatureBuilder):
    """
    Enhanced raster builder that includes ego kinematics and agent context
    """
    def get_features_from_scenario(self, scenario, iteration: int) -> Dict[str, np.ndarray]:
        # Original raster features
        features = super().get_features_from_scenario(scenario, iteration)

        # Ego kinematics
        ego_state = scenario.get_ego_state_at_iteration(iteration)
        kinematics = np.array([
            ego_state.dynamic_car_state.speed,
            ego_state.dynamic_car_state.acceleration,
            ego_state.dynamic_car_state.angular_velocity
        ], dtype=np.float32)

        # Agent context (using VectorSetMap)
        agent_features = VectorSetMap.vector_set_map_from_scenario(
            scenario, iteration, self._map_features
        )

        return {
            "raster": features.data,
            "kinematics": kinematics,
            "agents": agent_features
        }
