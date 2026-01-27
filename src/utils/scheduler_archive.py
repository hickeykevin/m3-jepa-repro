"""
M3-JEPA optimization scheduler utilities.

This module contains functions for initializing optimizers, schedulers, and handling
task-specific optimization parameters as described in the M3-JEPA paper.
"""

import torch
import torch.optim as optim
from torch.optim.lr_scheduler import LRScheduler as BaseLRScheduler
import math


class M3JepaLRScheduler(BaseLRScheduler):
    """Custom learning rate scheduler with warmup + cosine annealing."""

    def __init__(
        self,
        optimizer: optim.Optimizer,
        start_lr: float,
        ref_lr: float,
        final_lr: float,
        warmup_iterations: int,
        total_iterations: int,
        last_epoch: int = -1,
    ):
        self.start_lr = start_lr
        self.ref_lr = ref_lr
        self.final_lr = final_lr
        self.warmup_iterations = warmup_iterations
        self.total_iterations = total_iterations
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        step = self.last_epoch
        if step < self.warmup_iterations:
            lr = (
                self.start_lr
                + (self.ref_lr - self.start_lr) * step / self.warmup_iterations
            )
        else:
            progress = (step - self.warmup_iterations) / max(
                self.total_iterations - self.warmup_iterations, 1
            )
            lr = self.final_lr + 0.5 * (self.ref_lr - self.final_lr) * (
                1 + math.cos(math.pi * progress)
            )
        return [lr for _ in self.base_lrs]

    def step(self, epoch=None):
        super().step(epoch)
        return self.get_last_lr()[0] if self.get_last_lr() else self.start_lr


class WDScheduler:
    """Custom weight decay scheduler with warmup + cosine annealing."""

    def __init__(
        self,
        optimizer: optim.Optimizer,
        wd: float,
        final_wd: float,
        warmup_iterations: int,
        total_iterations: int,
    ):
        self.optimizer = optimizer
        self.wd = wd
        self.final_wd = final_wd
        self.warmup_iterations = warmup_iterations
        self.total_iterations = total_iterations
        self.step_count = 0
        self._last_wd = None

    def step(self) -> float:
        step = self.step_count
        if step < self.warmup_iterations:
            wd = self.wd
        else:
            progress = (step - self.warmup_iterations) / max(
                self.total_iterations - self.warmup_iterations, 1
            )
            wd = self.final_wd + 0.5 * (self.wd - self.final_wd) * (
                1 + math.cos(math.pi * progress)
            )
        for param_group in self.optimizer.param_groups:
            param_group["weight_decay"] = wd
        self.step_count += 1
        self._last_wd = wd
        return wd

    def get_last_wd(self) -> float:
        return self._last_wd if self._last_wd is not None else self.wd


def adjust_optimizer_params(
    optimizer: optim.Optimizer,
    task: str,
    task_opt_params: Dict[str, Dict[str, float]],
    verbose: bool = False,
) -> None:
    """
    Dynamically adjust optimizer parameters based on current task.

    Args:
        optimizer: The optimizer to adjust
        task: Current task name
        task_opt_params: Dictionary mapping task names to optimization parameters
        verbose: Whether to print debug information about parameter changes
    """
    if task not in task_opt_params:
        if verbose:
            print(
                f"Warning: Task '{task}' not found in task_opt_params. Available tasks: {list(task_opt_params.keys())}"
            )
        return

    params = task_opt_params[task]

    # Validate required parameters
    required_keys = ["ref_lr", "wd"]
    missing_keys = [key for key in required_keys if key not in params]
    if missing_keys:
        if verbose:
            print(
                f"Warning: Missing required parameters for task '{task}': {missing_keys}"
            )
        return

    # Apply task-specific scaling relative to a baseline task (use first task as baseline)
    baseline_task = list(task_opt_params.keys())[0]
    baseline_params = task_opt_params[baseline_task]

    # Validate baseline parameters
    missing_baseline_keys = [key for key in required_keys if key not in baseline_params]
    if missing_baseline_keys:
        if verbose:
            print(
                f"Warning: Missing required baseline parameters for task '{baseline_task}': {missing_baseline_keys}"
            )
        return

    lr_scale = params["ref_lr"] / baseline_params["ref_lr"]
    wd_scale = params["wd"] / baseline_params["wd"]

    if verbose:
        print(f"Adjusting optimizer for task '{task}':")
        print(
            f"  LR scale: {lr_scale:.3f} (task: {params['ref_lr']:.1e} / baseline: {baseline_params['ref_lr']:.1e})"
        )
        print(
            f"  WD scale: {wd_scale:.3f} (task: {params['wd']:.3f} / baseline: {baseline_params['wd']:.3f})"
        )

    for i, param_group in enumerate(optimizer.param_groups):
        # Store original values if not already stored
        if "original_lr" not in param_group:
            param_group["original_lr"] = param_group["lr"]
            param_group["original_wd"] = param_group["weight_decay"]
            if verbose:
                print(
                    f"  Stored original values for group {i}: lr={param_group['original_lr']:.1e}, wd={param_group['original_wd']:.3f}"
                )

        # Store previous values for comparison
        prev_lr = param_group["lr"]
        prev_wd = param_group["weight_decay"]

        # Apply scaling to original values
        param_group["lr"] = param_group["original_lr"] * lr_scale
        param_group["weight_decay"] = param_group["original_wd"] * wd_scale

        if verbose:
            print(
                f"  Group {i}: lr {prev_lr:.1e} -> {param_group['lr']:.1e}, wd {prev_wd:.3f} -> {param_group['weight_decay']:.3f}"
            )

    if verbose:
        print(
            f"  Successfully adjusted {len(optimizer.param_groups)} parameter group(s)"
        )
