import lightning.pytorch as pl
from lightning.pytorch.callbacks import Callback
from torch.optim.lr_scheduler import CosineAnnealingLR
import logging
from typing import Dict, Any, List, Optional
from src.utils import RankedLogger

logger = RankedLogger(__name__)


class WarmupCosineSchedulerCallback(Callback):
    """
    Callback for linear LR warmup for multiple optimizers/tasks,
    followed by epoch-based CosineAnnealingLR (handled by Lightning).
    Tracks warmup progress per-task, not global step.
    """

    def __init__(
        self,
        proxy_tasks: List[str],
        task_configs: Dict[str, Any],
    ):
        """
        Initialize the WarmupCosineSchedulerCallback.

        Args:
            proxy_tasks (List[str]): List of task names. Eg. ['task1', 'task2']
            task_configs (Dict[str, Any]): Dictionary of task configurations.
            Eg. {'task1': {'warmup_steps': 100, 'initial_lr': 0.0001}, 'task2': {'warmup_steps': 200, 'initial_lr': 0.0002}}
        """
        super().__init__()
        self.proxy_tasks = proxy_tasks
        self.task_configs = task_configs

        self.initial_lrs: Dict[int, float] = {}
        self.warmup_total_steps: Dict[int, int] = {}
        self.warmup_start_lrs: Dict[int, float] = {}
        self.task_step_counts: Dict[str, int] = {}  # Track steps per task

        logger.info("Initialized WarmupCosineSchedulerCallback.")

    def on_fit_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        for i, task_name in enumerate(self.proxy_tasks):
            task_params = self.task_configs.get(task_name, {})
            initial_lr = (
                task_params.get("initial_lr", pl_module.hparams.lr)
                or pl_module.hparams.lr
            )
            self.initial_lrs[i] = initial_lr

            warmup_steps = task_params.get("warmup_steps", 0) or 0
            self.warmup_total_steps[i] = warmup_steps

            warmup_start_lr = (
                task_params.get("warmup_start_lr", initial_lr) or initial_lr
            )
            self.warmup_start_lrs[i] = warmup_start_lr

            self.task_step_counts[task_name] = 0  # Initialize counter

        logger.info(
            f"Warmup scheduling configured for {len(self.initial_lrs)} optimizers."
        )
        for idx, steps in self.warmup_total_steps.items():
            logger.info(
                f"Optimizer {idx} ({self.proxy_tasks[idx]}): Warmup steps = {steps}"
            )

    def on_train_batch_start(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        batch: Any,
        batch_idx: int,
    ) -> None:
        current_task_name = pl_module.current_task_name

        if current_task_name not in self.proxy_tasks:
            return

        current_optimizer_idx = self.proxy_tasks.index(current_task_name)
        optimizer = pl_module.optimizers()[current_optimizer_idx]
        total_warmup_steps = self.warmup_total_steps.get(current_optimizer_idx, 0)

        # Increment step count for this task
        self.task_step_counts[current_task_name] += 1
        task_step = self.task_step_counts[current_task_name]

        if total_warmup_steps > 0 and task_step <= total_warmup_steps:
            initial_lr = self.initial_lrs[current_optimizer_idx]
            warmup_start_lr = self.warmup_start_lrs[current_optimizer_idx]
            progress = task_step / total_warmup_steps
            current_lr = warmup_start_lr + (initial_lr - warmup_start_lr) * progress

            for param_group in optimizer.param_groups:
                param_group["lr"] = current_lr
