from contextlib import nullcontext
from typing import Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from . import utils
from .utils import NullScaler


class Config(metaclass=utils.ReprMeta):
    """Training defaults overridden by the MEGC experiment configuration."""

    action_units = None
    criterion = None
    evaluation_fn = None
    optimizer = None
    device = None
    print_loss_interval = None
    validation_interval = None
    epochs = None
    scheduler = None
    # Dataloader
    batch_size = 32
    train_transform = {"spatial": None, "temporal": None}
    test_transform = {"spatial": None, "temporal": None}
    mixup_fn = None
    num_workers = 2
    model = None
    channels_last = torch.contiguous_format
    loss_scaler = None
    weights_name = None


class MEGCValidator:
    """Data loading and optimization for composite leave-one-subject-out training."""

    def __init__(self, config: Config, verbose: bool = True):
        self.verbose = verbose
        self.cf = config
        self.disable_tqdm = False
        self.split_column = "subject"
        # Create evaluation_fn here as it is used outside validate_split function
        if not isinstance(self.cf.evaluation_fn, Sequence):
            self.cf.evaluation_fn = [self.cf.evaluation_fn]

        self.evaluation_fn = utils.MultiMetric(self.cf.evaluation_fn)

        self.printer = utils.Printer(self.cf, split_column=self.split_column)

        self.amp_autocast = nullcontext
        if self.cf.loss_scaler:
            self.amp_autocast = torch.cuda.amp.autocast

        # Validate config
        utils.validate_config(self.cf, Config)

    def get_data_loader(
        self, data: np.ndarray, labels: np.ndarray, train: bool
    ) -> torch.utils.data.DataLoader:
        """Constructs pytorch dataloader

        Uses np.ndarray to construct a pytorch dataloader and applies transforms.

        Parameters
        ----------
        data : np.ndarray
            The raw data (RGB or optical flow)
        labels : np.ndarray
            Labels corresponding to the input data.
        train : bool
            When set to true applies train transforms, otherwise uses test transforms

        Returns
        -------
        out : torch.utils.data.Dataloader
            Returns a torch dataloader object for training
        """
        if train:
            transform = self.cf.train_transform
            batch_size = self.cf.batch_size
        else:
            transform = self.cf.test_transform
            # Divide by four to ensure not using too much memory
            batch_size = max(1, self.cf.batch_size // 4)
        dataset = utils.MEData(
            data,
            labels,
            spatial_transform=transform["spatial"],
            temporal_transform=transform["temporal"],
        )
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=train,
            num_workers=self.cf.num_workers,
            pin_memory=True,
        )
        return dataloader

    @staticmethod
    def split_data(
        split_column: pd.Series, data: np.ndarray, labels: np.ndarray, split_name: str
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Splits data based on the split_column and split_name.
        E.g., df["dataset"] == "smic"
        """
        train_idx = split_column[split_column != split_name].index.tolist()
        test_idx = split_column[split_column == split_name].index.tolist()
        return data[train_idx], labels[train_idx], data[test_idx], labels[test_idx]

    def setup_training(self) -> None:
        """Setup training components

        Sets up the training modules, including model, criterion, optimizer, scheduler
        and mixup. This function can be overwritten to setup custom objects.
        """
        self.model = self.cf.model()
        self.criterion = self.cf.criterion()
        self.model.to(self.cf.device, memory_format=self.cf.channels_last)
        self.optimizer = self.cf.optimizer(self.model.parameters())
        self.scheduler = (
            self.cf.scheduler(self.optimizer) if self.cf.scheduler else None
        )
        self.mixup_fn = self.cf.mixup_fn() if self.cf.mixup_fn else None
        self.loss_scaler = (
            self.cf.loss_scaler() if self.cf.loss_scaler else NullScaler()
        )
