"""Callbacks shared across hyperparameter search files."""

import lightning as L


class ValDiceTracker(L.Callback):
    """Records val/dice at each validation epoch so that hyperparameter
    selection uses the best epoch rather than the final one."""

    def __init__(self):
        super().__init__()
        self.epoch_dices = []

    def on_validation_epoch_end(self, trainer, pl_module):
        if "val/dice" in trainer.callback_metrics:
            self.epoch_dices.append(trainer.callback_metrics["val/dice"].item())

    def best_val_dice(self) -> float:
        return max(self.epoch_dices) if self.epoch_dices else 0.0
