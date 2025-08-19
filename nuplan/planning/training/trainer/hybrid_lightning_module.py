import pytorch_lightning as pl
import torch
from torch.optim import Optimizer
from typing import Dict, Any

from nuplan.planning.training.training_expert_dataset import ExpertDataset


class HybridLightningModule(pl.LightningModule):
    def __init__(
        self,
        model: torch.nn.Module,
        expert_dataset: ExpertDataset,
        training_metric: str,  # Add this parameter
        lr: float = 1e-4,
        initial_expert_weight: float = 0.7,
        min_expert_weight: float = 0.2,
        expert_decay: float = 0.99,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=['model', 'expert_dataset'])
        self.model = model
        self.expert_dataset = expert_dataset
        self.training_metric = training_metric  # Store the metric
        self.current_expert_weight = initial_expert_weight

        # Initialize metric calculators
        self.val_metrics = {
            'avg_displacement_error': self._calculate_ade,
            'final_displacement_error': self._calculate_fde,
            # Add other metrics as needed
        }

    def validation_step(self, batch, batch_idx):
        features, targets = batch
        predictions = self.model(features)

        # Calculate the specified metric
        metric_value = self.val_metrics[self.training_metric](predictions, targets)

        # Log the metric
        self.log(f'val<REDACTED> metric_value, prog_bar=True)
        return metric_value

    def _calculate_ade(self, predictions, targets):
        """Calculate Average Displacement Error"""
        return torch.mean(torch.norm(predictions['trajectory'].data - targets, dim=-1))

    def _calculate_fde(self, predictions, targets):
        """Calculate Final Displacement Error"""
        final_pred = predictions['trajectory'].data[:, -1, :2]
        final_target = targets[:, -1, :2]
        return torch.mean(torch.norm(final_pred - final_target, dim=-1))

    def training_step(self, batch: Dict[str, Any], batch_idx: int) -> torch.Tensor:
        # RL loss (from environment)
        features, targets = batch['features'], batch['targets']
        predictions = self.model(features)
        rl_loss = self._compute_loss(predictions, targets)

        # Expert imitation loss
        expert_batch = self.expert_dataset.sample_batch()
        exp_predictions = self.model(expert_batch['features'])
        imitation_loss = self._compute_loss(exp_predictions, expert_batch['targets'])

        # Combined loss
        total_loss = (1 - self.current_expert_weight) * rl_loss + self.current_expert_weight * imitation_loss

        # Logging
        self.log_dict({
            'train<REDACTED> total_loss,
            'train<REDACTED> rl_loss,
            'train<REDACTED> imitation_loss,
            'train<REDACTED> self.current_expert_weight
        }, prog_bar=True)

        return total_loss

    def _compute_loss(self, predictions: Dict[str, torch.Tensor], targets: torch.Tensor) -> torch.Tensor:
        """Compute MSE loss between predicted and target trajectories"""
        return torch.nn.functional.mse_loss(predictions['trajectory'].view(-1), targets.view(-1))

    def on_train_epoch_end(self) -> None:
        # Reduce expert influence after each epoch
        self.current_expert_weight = max(
            self.hparams.min_expert_weight,
            self.current_expert_weight * self.hparams.expert_decay
        )
        self.log('train<REDACTED> self.current_expert_weight)

    def configure_optimizers(self) -> Optimizer:
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)
