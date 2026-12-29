import random
import warnings
from functools import partial
from typing import Iterable, List

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import Dataset


class MultiClassF1Score(nn.Module):
    """Multi class F1-Score

    Computes the F1-Score for multi class outputs.

    Parameters
    ----------
    average : str, default="macro"
        F1-Score is computed for individual classes as binary and the results are
        then aggregated together based on the average strategy. See scikit-learn
        documentation for more.
    """

    def __init__(self, average: str = "macro"):
        super().__init__()
        self.average = average

    def forward(self, labels: torch.tensor, outputs: torch.tensor) -> List[float]:
        _, predictions = outputs.max(1)
        result = f1_score(labels, predictions, average=self.average)
        return result


class MultiMetric:
    """Allows the use of multiple different metrics at the same time"""

    def __init__(self, metric_objects: Iterable[nn.Module]):
        self.metrics = [metric() for metric in metric_objects]

    def __call__(self, y: torch.Tensor, p: torch.Tensor) -> List[float]:
        return [metric(y, p) for metric in self.metrics]


class MEData(Dataset):
    """Micro-expression dataloader

    A pytorch dataset for performing data loading in batches and applying
    transformations.
    """

    def __init__(
        self,
        frames: np.ndarray,
        labels: np.ndarray,
        temporal_transform=None,
        spatial_transform=None,
    ):
        self.frames = frames
        self.labels = labels
        self.temporal_transform = temporal_transform
        self.spatial_transform = spatial_transform

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, idx: int):
        sample = self.frames[idx]
        if len(sample.shape) == 4:  # Video
            sample = torch.tensor(sample)
            if self.temporal_transform:
                sample = self.temporal_transform(sample)
            if self.spatial_transform:
                sample = sample.permute(0, 3, 1, 2)  # THWC -> TCHW
                # Assumes that the transform is for video, e.g., pytorchvideo
                sample = self.spatial_transform(sample)
                sample = sample.permute(0, 2, 3, 1)  # TCHW -> THWC
            sample = sample.permute(3, 0, 1, 2)  # THWC -> CTHW

        elif len(sample.shape) == 3:  # Optical flow
            if self.spatial_transform:
                sample = torch.tensor(sample)
                sample = self.spatial_transform(sample)
        else:
            raise NotImplementedError("Only works for len(video.shape) == 3 or 4")

        label = self.labels[idx]
        return sample, label


def set_random_seeds(seed: int = 1) -> None:
    """Sets a random seed

    Sets seed across python, numpy and torch of stochastic functions
    for deterministic output.

    Parameters
    ----------
    seed : int
        Seed value that can be used for reproducing results.
    """
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class Printer:
    def __init__(self, config, split_column):
        self.cf = config
        self.split_column = split_column

    @staticmethod
    def metric_name(metric):
        return metric.func.__name__ if isinstance(metric, partial) else metric.__name__

    def print_train_test_evaluation(self, train_metrics, test_metrics, split_name, n):
        for i, (train, test) in enumerate(zip(train_metrics, test_metrics)):
            if len(train_metrics) > 1:
                print(self.metric_name(self.cf.evaluation_fn[i]))
            print(
                f"{self.split_column.capitalize()}: {split_name}, n={n} | "
                f"train_mean: {np.mean(train):.4} | test_mean: {np.mean(test):.4}"
            )


class ConfigException(Exception):
    """Error in config type"""


class NullScaler:
    """NullScaler that does nothing

    If LossScaler is not used in conjunction with amp autocast
    it is replaced by NullScaler to resume normal training.
    """

    @staticmethod
    def scale(loss):
        return loss

    @staticmethod
    def step(optimizer):
        optimizer.step()

    @staticmethod
    def update():
        pass


def _get_attributes_of_class(cls):
    return [attribute for attribute in dir(cls) if attribute[:2] != "__"]


def _try_if_object_callable(obj):
    """Tests if an object is callable. If not, raise a ConfigException."""
    if obj is None:
        return
    try:
        obj()
    except TypeError as e:
        raise ConfigException(
            "Check that the objects in config are not constructed yet"
            f" for object {obj}. {e}"
        )


def _difference_to_default_config(config, default_config):
    default_attributes = set(_get_attributes_of_class(default_config))
    attributes = set(_get_attributes_of_class(config))
    difference = attributes - default_attributes
    return difference


class ReprMeta(type):
    """Defines __repr__ for class names

    ReprMeta can be used as a metaclass for classes that are used without creating
    an instance of the class. The ReprMeta then provides a __repr__ function for such
    objects, in which the class variables and their corresponding values are returned.
    """

    def __repr__(cls):
        # Query class variables
        variables = [key for key in cls.__dict__ if not key.startswith("__")]
        # Print a dict with class variable and its value
        return str(
            {variable_name: getattr(cls, variable_name) for variable_name in variables}
        )


def validate_config(config, default_config):
    """Validates whether the given objects are in the correct form."""
    object_names = ["criterion", "evaluation_fn", "mixup_fn", "model"]
    for object_name in object_names:
        if isinstance(getattr(config, object_name), list):
            for obj in getattr(config, object_name):
                _try_if_object_callable(obj)
        else:
            _try_if_object_callable(getattr(config, object_name))
    # Validate optimizer seperately
    if "param_groups" in config.optimizer.__dict__:
        raise ConfigException(
            "Check that the optimizer in config is not constructed yet."
        )
    config_difference = _difference_to_default_config(config, default_config)
    if config_difference:
        warnings.warn(
            UserWarning(
                f"Additional attribute(s) found: {config_difference}."
                "See if there are typos."
            )
        )
