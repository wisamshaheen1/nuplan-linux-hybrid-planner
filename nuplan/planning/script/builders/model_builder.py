import logging
from hydra.utils import instantiate
from omegaconf import DictConfig

from nuplan.planning.script.builders.feature_builder import build_feature_builders
from nuplan.planning.script.builders.target_builder import build_target_builders
from nuplan.planning.script.builders.utils.utils_type import validate_type
from nuplan.planning.training.modeling.torch_module_wrapper import TorchModuleWrapper

logger = logging.getLogger(__name__)


def build_torch_module_wrapper(cfg: DictConfig) -> TorchModuleWrapper:
    """
    Builds the NN module.
    :param cfg: DictConfig. Configuration that is used to run the experiment.
    :return: Instance of TorchModuleWrapper.
    """
    logger.info('Building TorchModuleWrapper...')

    # Build dependencies from config
    feature_builders = build_feature_builders(cfg.feature_builders)
    target_builders = build_target_builders(cfg.target_builders)
    future_trajectory_sampling = instantiate(cfg.future_trajectory_sampling)

    # Special case for custom model
    if cfg.model_name == "ddpg_env_model":
        from nuplan.planning.training.modeling.models.ddpg_env_model import DDPGEnvModelWrapper
        model = DDPGEnvModelWrapper(
            feature_builders=feature_builders,
            target_builders=target_builders,
            future_trajectory_sampling=future_trajectory_sampling,
            num_input_channels=cfg.num_input_channels,
            pretrained=cfg.pretrained,
            kinematics_dim=cfg.kinematics_dim,
            agent_dim=cfg.agent_dim,
            max_agents=cfg.max_agents
        )
    else:
        # Generic case
        model = instantiate(cfg)

    validate_type(model, TorchModuleWrapper)
    logger.info('Building TorchModuleWrapper...DONE!')
    return model

