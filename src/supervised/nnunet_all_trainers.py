"""
Custom nnUNet trainers to match the SSL finetuning budget: 150 epochs and 250 iterations per epoch
(nnunet default). This includes a trainer for 5-fold cross-validation and trainers for single fold 
training. There are also trainers for label efficiency experiments, where we train on a subset of 
the downstream dataset.

Install once before training, for example:
    cp src/supervised/nnunet_150epochs_single_fold_label_eff.py \
   $(python -c "import nnunetv2, os; print(os.path.join(os.path.dirname(nnunetv2.__file__), 'training/nnUNetTrainer/variants/training_length/'))")
"""
import torch
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class nnUNetTrainer_150epochs(nnUNetTrainer):
    def __init__(self, plans: dict, configuration: str, fold: int,
                 dataset_json: dict, device: torch.device = torch.device('cuda')):
        super().__init__(plans=plans, configuration=configuration, fold=fold,
                         dataset_json=dataset_json, device=device)
        self.num_epochs = 150
        # self.num_iterations_per_epoch = 250 default
        # self.num_val_iterations_per_epoch = 50 default
        # self.num_epochs = 1000 default


class nnUNetTrainer_150epochs_SingleFold(nnUNetTrainer):
    def __init__(self, plans, configuration, fold, dataset_json,
                 device=torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 150


class nnUNetTrainer_150epochs_LabelEff_8(nnUNetTrainer):
    def __init__(self, plans, configuration, fold, dataset_json,
                 device=torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 150


class nnUNetTrainer_150epochs_LabelEff_83(nnUNetTrainer):
    def __init__(self, plans, configuration, fold, dataset_json,
                 device=torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 150


class nnUNetTrainer_150epochs_LabelEff_330(nnUNetTrainer):
    def __init__(self, plans, configuration, fold, dataset_json,
                 device=torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 150

class nnUNetTrainer_150epochs_CARE_LabelEff_1(nnUNetTrainer):
    def __init__(self, plans, configuration, fold, dataset_json,
                 device=torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 150


class nnUNetTrainer_150epochs_CARE_LabelEff_6(nnUNetTrainer):
    def __init__(self, plans, configuration, fold, dataset_json,
                 device=torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 150


class nnUNetTrainer_150epochs_CARE_LabelEff_21(nnUNetTrainer):
    def __init__(self, plans, configuration, fold, dataset_json,
                 device=torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 150