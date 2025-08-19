import torch
import numpy as np
from torch.nn.utils.rnn import pad_sequence

def agent_collate_fn(batch):
    """
    Custom collate function to handle:
    - Raster images
    - Kinematics vectors
    - Agent features
    """
    batch_raster = []
    batch_kinematics = []
    batch_agents = []

    for item in batch:
        batch_raster.append(torch.tensor(item["raster"], dtype=torch.float32))
        batch_kinematics.append(torch.tensor(item["kinematics"], dtype=torch.float32))
        batch_agents.append(torch.tensor(item["agents"], dtype=torch.float32))

    # Stack raster and kinematics
    raster = torch.stack(batch_raster)
    kinematics = torch.stack(batch_kinematics)

    # Pad agent features
    agents = pad_sequence(batch_agents, batch_first=True)

    return {
        "raster": raster,
        "kinematics": kinematics,
        "agents": agents
    }
