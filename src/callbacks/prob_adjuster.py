import lightning.pytorch as pl
from lightning.pytorch.callbacks import Callback

# We no longer need to import torch.distributed directly
import random
import math
from typing import Dict, Any, List
from src.utils import RankedLogger

logger = RankedLogger(__name__)


class DummyProbabilityAdjusterCallback(Callback):
    """
    Dummy callback that selects tasks with equal probability.
    Compatible with DDP and single-device training.
    """

    def __init__(self, task_prob_params: dict[str, dict[str, float]] = None, **kwargs):
        super().__init__()
        # Prioritize proxy_tasks if passed directly (e.g. from Hydra experiment config)
        self.proxy_tasks = kwargs.get("proxy_tasks", None)
        
        if self.proxy_tasks is None:
            if not task_prob_params:
                raise ValueError("Either `proxy_tasks` or `task_prob_params` must be provided.")
            self.proxy_tasks = list(task_prob_params.keys())
        
        self.num_tasks = len(self.proxy_tasks)
        self.probabilities = {task: 1.0 / self.num_tasks for task in self.proxy_tasks}
        logger.info(
            f"Initialized DummyProbabilityAdjusterCallback for tasks: {self.proxy_tasks}"
        )

    def update_metrics(self, metrics: Dict[str, float]) -> None:
        # No-op for dummy adjuster
        pass

    def on_train_epoch_start(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        # No-op for dummy adjuster
        pass

    def on_train_batch_start(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        batch: Any,
        batch_idx: int,
    ) -> None:
        """
        Select a task for the current batch with uniform probability and broadcast to all ranks.
        """
        choice_container = {"task_name": ""}
        if trainer.is_global_zero:
            selected_task = random.choice(self.proxy_tasks)
            choice_container["task_name"] = selected_task

        synced_choice = trainer.strategy.broadcast(choice_container, src=0)
        pl_module.current_task_name = synced_choice["task_name"]


class ProbabilityAdjusterCallback(Callback):
    """
    A self-contained, task-agnostic callback that adjusts and samples task probabilities.
    It works with an arbitrary number of tasks and is compatible with both DDP and
    single-device training using PyTorch Lightning's native synchronization.
    """

    def __init__(
        self,
        task_prob_params: dict[str, dict[str, float]],
        adjustment_step: float = 0.01,
    ):
        """
        Args:
            task_prob_params (Dict[str, Any]): A dictionary containing task-specific parameters. Eg:
                {
                    "task1": {"min_prob": 0.2, "base_prob": 0.5, "max_prob": 0.9},
                    "task2": {"min_prob": 0.2, "base_prob": 0.5, "max_prob": 0.8},
                    ...
                }
            adjustment_step (float): The step size for probability adjustments.
        """
        super().__init__()
        if not task_prob_params:
            raise ValueError("`task_prob_params` dictionary cannot be empty.")

        self.proxy_tasks = list(task_prob_params.keys())
        self.step = adjustment_step

        # --- Store task-specific min/max probabilities ---
        self.min_probs: Dict[str, float] = {}
        self.max_probs: Dict[str, float] = {}
        for task in self.proxy_tasks:
            params = task_prob_params.get(task, {})
            self.min_probs[task] = params.get("min_prob", 0.1)
            self.max_probs[task] = params.get("max_prob", 0.9)

        # --- Initialize probabilities and recalls ---
        num_tasks = len(self.proxy_tasks)
        self.probabilities: Dict[str, float] = {
            task: 1.0 / num_tasks for task in self.proxy_tasks
        }
        self.task_recalls: Dict[str, float] = self.probabilities.copy()

        logger.info(
            f"Initialized task-agnostic ProbabilityAdjusterCallback for {num_tasks} tasks."
        )
        logger.info(f"Initial probabilities: {self.probabilities}")

    def update_metrics(self, metrics: Dict[str, float]) -> None:
        """Public method for the LightningModule to push updated metrics to this callback."""
        for task_name, metric_value in metrics.items():
            if task_name in self.task_recalls:
                self.task_recalls[task_name] = metric_value
        log_msg = ", ".join(
            [f"{task}={recall:.3f}" for task, recall in self.task_recalls.items()]
        )
        logger.info(f"Callback metrics updated: {log_msg}")

    def on_train_epoch_start(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        """Update probabilities for the upcoming training epoch using a generalized heuristic."""
        if not self.task_recalls or len(self.task_recalls) < 2:
            return

        average_recall = sum(self.task_recalls.values()) / len(self.task_recalls)
        decay_factor = 0.5 * (
            1 + math.cos(math.pi * trainer.current_epoch / trainer.max_epochs)
        )
        decayed_step = self.step * decay_factor

        adjusted_probs = {}
        for task_name in self.proxy_tasks:
            current_prob = self.probabilities[task_name]
            performance = self.task_recalls[task_name]
            adjusted_probs[task_name] = (
                current_prob + decayed_step
                if performance < average_recall
                else current_prob - decayed_step
            )

        for task_name in self.proxy_tasks:
            adjusted_probs[task_name] = max(
                self.min_probs[task_name],
                min(self.max_probs[task_name], adjusted_probs[task_name]),
            )

        total_prob = sum(adjusted_probs.values())
        if total_prob > 0:
            for task_name in self.proxy_tasks:
                self.probabilities[task_name] = adjusted_probs[task_name] / total_prob
        else:
            num_tasks = len(self.proxy_tasks)
            self.probabilities = {task: 1.0 / num_tasks for task in self.proxy_tasks}

        for task_name, prob in self.probabilities.items():
            pl_module.log(f"task_prob/{task_name}", prob, on_epoch=True)

        log_msg = ", ".join(
            [f"{task}={prob:.3f}" for task, prob in self.probabilities.items()]
        )
        logger.info(f"Epoch {trainer.current_epoch}: Updated task probs: {log_msg}")

    def on_train_batch_start(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        batch: Any,
        batch_idx: int,
    ) -> None:
        """
        Select a task for the current batch and communicate it to the LightningModule.
        This method is compatible with both DDP and single-device training using
        the trainer.strategy.broadcast method.
        """
        # Prepare a container object. On rank 0, we'll populate it.
        # On other ranks, it will be overwritten by the broadcasted object.
        choice_container = {"task_name": ""}

        if trainer.is_global_zero:
            tasks = list(self.probabilities.keys())
            weights = list(self.probabilities.values())
            selected_task = random.choices(tasks, weights=weights, k=1)[0]
            choice_container["task_name"] = selected_task

        # Use Lightning's native broadcast. This will send the `choice_container`
        # from rank 0 to all other ranks. In a single-device setting, it's a no-op.
        synced_choice = trainer.strategy.broadcast(choice_container, src=0)

        # All processes now have the same task name.
        pl_module.current_task_name = synced_choice["task_name"]
