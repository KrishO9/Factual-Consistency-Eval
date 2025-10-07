import time
import logging
from typing import Dict, Optional, List
from torch.utils.data import Dataset
from transformers import Trainer

logger = logging.getLogger(__name__)

class CustomTrainer(Trainer):
    """A custom trainer to support evaluation on multiple datasets and before training starts."""
    
    def __init__(self, eval_before_train=True, *args, **kwargs):
        super(CustomTrainer, self).__init__(*args, **kwargs)
        self.eval_before_train = eval_before_train

    def train(self, resume_from_checkpoint=None, trial=None, **kwargs):
        if self.eval_before_train:
            self.state.global_step = 0
            if isinstance(self.eval_dataset, dict):
                all_metrics = {}
                for eval_dataset_name, eval_dataset in self.eval_dataset.items():
                    metrics = self.evaluate(
                        eval_dataset=eval_dataset,
                        metric_key_prefix=f"eval_{eval_dataset_name}",
                    )
                    logger.info(f'Initial metrics ({eval_dataset_name}): {metrics}')
                    self.log(metrics)
                    all_metrics.update(metrics)
                self.control = self.callback_handler.on_evaluate(self.args, self.state, self.control, all_metrics)
            else:
                metrics = self.evaluate()
                logger.info(f'Initial metrics: {metrics}')
            self.eval_before_train = False

        super(CustomTrainer, self).train(resume_from_checkpoint, trial, **kwargs)

    def _maybe_log_save_evaluate(self, tr_loss, model, trial, epoch, ignore_keys_for_eval):
        if self.control.should_log:
            logs: Dict[str, float] = {}
            tr_loss_scalar = self._nested_gather(tr_loss).mean().item()
            tr_loss -= tr_loss
            logs["loss"] = round(tr_loss_scalar / (self.state.global_step - self._globalstep_last_logged), 4)
            logs["learning_rate"] = self._get_learning_rate()
            self._total_loss_scalar += tr_loss_scalar
            self._globalstep_last_logged = self.state.global_step
            self.log(logs)

        if self.control.should_evaluate:
            if isinstance(self.eval_dataset, dict):
                all_metrics = {}
                for eval_dataset_name, eval_dataset in self.eval_dataset.items():
                    metrics = self.evaluate(
                        eval_dataset=eval_dataset,
                        ignore_keys=ignore_keys_for_eval,
                        metric_key_prefix=f"eval_{eval_dataset_name}"
                    )
                    all_metrics.update(metrics)
                self.control = self.callback_handler.on_evaluate(self.args, self.state, self.control, all_metrics)
            else:
                metrics = self.evaluate(ignore_keys=ignore_keys_for_eval)
            self._report_to_hp_search(trial, self.state.global_step, metrics)