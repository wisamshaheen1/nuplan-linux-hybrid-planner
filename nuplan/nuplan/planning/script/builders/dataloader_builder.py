from nuplan.planning.training.preprocessing.collate import agent_collate_fn
from torch.utils.data import DataLoader


def build_dataloader(dataset, config):
    return DataLoader(
        dataset,
        batch_size=config.dataloader.batch_size,
        num_workers=config.dataloader.num_workers,
        collate_fn=agent_collate_fn,  # Use custom collator
        pin_memory=True
    )
