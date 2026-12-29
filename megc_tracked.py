import copy
import hashlib
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm

from meb import core, utils


class MEGCValidatorTracked(core.MEGCValidator):
    SELECTION_METRICS = {"uf1": "macro F1", "accuracy": "ACC"}

    def __init__(
        self,
        config: core.Config,
        emotion_classes,
        gamma: float = 0.1,
        self_loss: bool = True,
        verbose: bool = True,
        early_stop_on_perfect: bool = False,
        selection_metric: str = "uf1",
    ):
        if selection_metric not in self.SELECTION_METRICS:
            raise ValueError("validator.selection_metric must be uf1 or accuracy")
        super().__init__(config, verbose)
        self.gamma = gamma
        self.self_loss = self_loss
        self.emotion_classes = list(emotion_classes)
        self.early_stop_on_perfect = early_stop_on_perfect
        self.selection_metric = selection_metric
        self._current_split = None

    @staticmethod
    def _model_logits(model_result):
        if isinstance(model_result, tuple):
            return model_result[0]
        return model_result

    @staticmethod
    def _metric_mean(metrics):
        return float(np.asarray(metrics[0], dtype=float).mean())

    def _selection_score(self, metrics, predictions, test_loader):
        # The first evaluation metric is macro F1.
        if getattr(self, "selection_metric", "uf1") == "uf1":
            return self._metric_mean(metrics)
        # The held-out loader is sequential and does not drop samples, so these
        # labels have exactly the same order as evaluate_model's predictions.
        labels = torch.as_tensor(test_loader.dataset.labels).cpu()
        if labels.ndim != 1 or len(labels) != len(predictions) or not len(labels):
            raise ValueError("ACC selection requires one label per test prediction")
        return float((predictions.detach().cpu().argmax(1) == labels).double().mean())

    @property
    def selection_metric_label(self):
        return self.SELECTION_METRICS[getattr(self, "selection_metric", "uf1")]

    def validate(
        self,
        df: pd.DataFrame,
        input_data,
        seed_n: int = 1,
        test_subject=None,
        test_dataset=None,
        seed_per_subject=False,
    ):
        utils.set_random_seeds(seed_n)

        label_encoder = LabelEncoder()
        labels = label_encoder.fit_transform(df["emotion"])
        learned_classes = label_encoder.classes_.tolist()
        expected_classes = self.emotion_classes
        if learned_classes != expected_classes:
            raise ValueError(
                "Configured emotion_classes must match LabelEncoder order: "
                f"expected {learned_classes}, got {expected_classes}"
            )
        print(f"MEGC emotion classes: {learned_classes}")

        subject_names = df["subject"].unique().tolist()
        if test_dataset is not None:
            if test_dataset not in df["dataset"].unique():
                raise ValueError(f"Unknown experiment.test_dataset: {test_dataset}")
            if (df.groupby("subject")["dataset"].nunique() > 1).any():
                raise ValueError("Subject IDs must be unique across MEGC component datasets")
            subject_names = df.loc[df["dataset"] == test_dataset, "subject"].unique().tolist()
        print(f"Test fold group: {test_dataset or 'all'}; training pool: all MEGC datasets")
        if test_subject is not None:
            matching_subjects = [
                subject
                for subject in subject_names
                if str(subject) == str(test_subject)
            ]
            if not matching_subjects:
                raise ValueError(f"Unknown experiment.test_subject: {test_subject}")
            subject_names = matching_subjects

        predictions = torch.empty(
            (len(df), len(learned_classes)), dtype=torch.float32
        )
        covered = torch.zeros(len(df), dtype=torch.bool)
        outputs_list = []

        for subject_name in subject_names:
            if seed_per_subject:
                # Stable across full runs, dataset shards and single-fold runs.
                key = f"{seed_n}:{subject_name}".encode()
                fold_seed = int.from_bytes(hashlib.sha256(key).digest()[:4], "big")
                utils.set_random_seeds(fold_seed)
            self._current_split = str(subject_name)
            print(f"Current test subject: {subject_name}")
            train_metrics, test_metrics, outputs_test = self.validate_split(
                df, input_data, labels, subject_name
            )
            outputs_list.append(outputs_test)

            subject_indices = np.flatnonzero(
                df["subject"].to_numpy() == subject_name
            )
            predictions[subject_indices] = outputs_test
            covered[subject_indices] = True
            self._save_predictions(df, labels, predictions, covered, seed_n, seed_per_subject)

            if self.verbose:
                self.printer.print_train_test_evaluation(
                    train_metrics,
                    test_metrics,
                    str(subject_name),
                    outputs_test.shape[0],
                )

        covered_labels = torch.as_tensor(labels)[covered]
        covered_predictions = predictions[covered]
        total_metrics = self.evaluation_fn(
            covered_labels, covered_predictions
        )

        print("\nMEGC aggregate metrics")
        print(f"Subjects evaluated: {len(subject_names)}")
        print(f"Samples evaluated: {int(covered.sum())}")
        print(f"Total: {total_metrics}")
        for dataset_name in df.loc[covered.numpy(), "dataset"].unique():
            dataset_mask = covered & torch.as_tensor(
                df["dataset"].to_numpy() == dataset_name
            )
            dataset_metrics = self.evaluation_fn(
                torch.as_tensor(labels)[dataset_mask],
                predictions[dataset_mask],
            )
            print(f"{dataset_name}: {dataset_metrics}")

        return outputs_list

    def _save_predictions(self, df, labels, predictions, covered, seed_n, seed_per_subject):
        """Save cumulative out-of-fold predictions after every completed subject."""
        run_dir = os.environ.get("MEGC_RUN_DIR")
        destination = Path(run_dir) if run_dir else Path(self.cf.weights_name or "runs_megc/manual")
        destination.mkdir(parents=True, exist_ok=True)
        # Full ordered metadata identifies sample positions across the three jobs.
        metadata = df.astype(str).to_json(orient="split", force_ascii=False)
        fingerprint = hashlib.sha256(metadata.encode()).hexdigest()
        mask = covered.numpy()
        temporary = destination / "oof_predictions.tmp.npz"
        np.savez_compressed(
            temporary,
            indices=np.flatnonzero(mask), logits=predictions[covered].numpy(),
            labels=labels[mask], datasets=df["dataset"].astype(str).to_numpy()[mask].astype(str),
            subjects=df["subject"].astype(str).to_numpy()[mask].astype(str),
            classes=np.asarray(self.emotion_classes), total_samples=len(df),
            fingerprint=fingerprint, seed=seed_n, seed_per_subject=seed_per_subject,
        )
        temporary.replace(destination / "oof_predictions.npz")

    def validate_split(
        self,
        df: pd.DataFrame,
        input_data,
        labels: np.ndarray,
        split_name,
    ):
        train_data, train_labels, test_data, test_labels = self.split_data(
            df[self.split_column], input_data, labels, split_name
        )
        train_loader = self.get_data_loader(train_data, train_labels, train=True)
        test_loader = self.get_data_loader(test_data, test_labels, train=False)

        self.setup_training()
        best_test_metrics, best_outputs_test = self.train_model(
            train_loader, test_loader, str(split_name)
        )
        train_metrics = self.evaluate_model(train_loader)
        return train_metrics, best_test_metrics, best_outputs_test

    def train_model(
        self,
        train_loader: torch.utils.data.DataLoader,
        test_loader: torch.utils.data.DataLoader,
        split_name: str,
    ):
        best_score = float("-inf")
        best_test_metrics = None
        best_outputs_test = None
        best_epoch = None

        for epoch in tqdm(range(self.cf.epochs), disable=self.disable_tqdm):
            self.train_one_epoch(epoch, train_loader)
            if self.scheduler:
                self.scheduler.step()

            if (
                self.cf.validation_interval
                and (epoch + 1) % self.cf.validation_interval == 0
            ):
                train_metrics = self.evaluate_model(train_loader)
                test_metrics, outputs_test = self.evaluate_model(
                    test_loader, test=True
                )
                self._print_validation(train_metrics, test_metrics, epoch)

                score = self._selection_score(test_metrics, outputs_test, test_loader)
                if getattr(self, "selection_metric", "uf1") == "accuracy":
                    print(f"Checkpoint selection metric: ACC={score:.6f}")
                if score > best_score:
                    best_score = score
                    best_epoch = epoch + 1
                    best_test_metrics = copy.deepcopy(test_metrics)
                    best_outputs_test = outputs_test.detach().cpu().clone()
                    self._save_checkpoint(
                        split_name, best_epoch, best_score
                    )

                # Stop only this subject after saving its perfect predictions.
                if self.early_stop_on_perfect and score == 1.0:
                    metric_description = (
                        "Testing ACC=1.000000"
                        if getattr(self, "selection_metric", "uf1") == "accuracy"
                        else "Testing metric mean=1.000000"
                    )
                    print(
                        f"Early stopping subject {split_name} at epoch {epoch + 1}: "
                        f"{metric_description}"
                    )
                    break

        if best_test_metrics is None:
            best_test_metrics, best_outputs_test = self.evaluate_model(
                test_loader, test=True
            )
            best_epoch = self.cf.epochs
            best_score = self._selection_score(best_test_metrics, best_outputs_test, test_loader)
            self._save_checkpoint(split_name, best_epoch, best_score)

        print(
            f"Using test metrics and outputs from best epoch {best_epoch} "
            f"({self.selection_metric_label}: {best_score:.6f})"
        )
        return best_test_metrics, best_outputs_test

    def _save_checkpoint(self, split_name, epoch, score):
        if not self.cf.weights_name:
            return

        run_dir = os.environ.get("MEGC_RUN_DIR")
        checkpoint_dir = (
            Path(run_dir) / "checkpoints"
            if run_dir
            else Path(self.cf.weights_name)
        )
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        safe_split_name = str(split_name).replace("/", "_")
        checkpoint_path = checkpoint_dir / f"{safe_split_name}_best.pth"
        temporary = checkpoint_path.with_suffix(".tmp")
        torch.save(
            {
                "epoch": epoch,
                "subject": str(split_name),
                "score": score,
                "selection_metric": getattr(self, "selection_metric", "uf1"),
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": (
                    self.scheduler.state_dict()
                    if self.scheduler is not None
                    else None
                ),
            },
            temporary,
        )
        temporary.replace(checkpoint_path)
        print(
            f"Saved best checkpoint for subject {split_name} to "
            f"{checkpoint_path} ({self.selection_metric_label}: {score:.6f})"
        )

    def _print_validation(self, train_metrics, test_metrics, epoch):
        print(f"Validating at epoch {epoch + 1}\n")
        print("-" * 80)
        for metric_index, (train_metric, test_metric) in enumerate(
            zip(train_metrics, test_metrics)
        ):
            if len(train_metrics) > 1:
                metric = self.cf.evaluation_fn[metric_index]
                print(self.printer.metric_name(metric))
            print(f"Training metric mean: {np.mean(train_metric):.6f}")
            print(f"Testing metric mean: {np.mean(test_metric):.6f}")
        print("-" * 80)

    def train_one_epoch(
        self, epoch: int, dataloader: torch.utils.data.DataLoader
    ):
        self.epoch = epoch
        self.model.train()

        for i, (inputs, labels) in enumerate(dataloader):
            inputs = inputs.to(
                self.cf.device, memory_format=self.cf.channels_last
            )
            labels = labels.to(self.cf.device)
            # FCLALoss uses pairwise batch relations and cannot form a useful
            # contrastive term for a singleton batch.
            if inputs.shape[0] == 1:
                continue

            self.optimizer.zero_grad()
            if self.mixup_fn:
                inputs, labels = self.mixup_fn(inputs.float(), labels)

            with self.amp_autocast():
                if self.self_loss:
                    model_result = self.model(
                        inputs.float(),
                        None,
                        labels,
                        use_emotion_labels=True,
                    )
                    if not isinstance(model_result, tuple) or len(model_result) < 2:
                        raise RuntimeError(
                            "self_loss requires the model to return "
                            "(logits, contrastive_loss)"
                        )
                    outputs, contrastive_loss = model_result[:2]
                else:
                    outputs = self._model_logits(
                        self.model(inputs.float(), force_cl=False)
                    )
                    contrastive_loss = torch.zeros(
                        (), device=self.cf.device
                    )

                classification_loss = self.criterion(outputs, labels)
                loss = classification_loss + self.gamma * contrastive_loss

            self.loss_scaler.scale(loss).backward()
            self.loss_scaler.step(self.optimizer)
            self.loss_scaler.update()

            if self.cf.print_loss_interval and i % self.cf.print_loss_interval == 0:
                print(
                    f"{datetime.now()} - INFO - Epoch "
                    f"[{epoch + 1}/{self.cf.epochs}]"
                    f"[{i + 1}/{len(dataloader)}] lr: "
                    f"{self.optimizer.param_groups[0]['lr']:>6f}, loss: "
                    f"{loss.item():>7f} = {classification_loss.item():>7f} "
                    f"+ {self.gamma} * {contrastive_loss.item():>7f}"
                )

    def evaluate_model(
        self, dataloader: torch.utils.data.DataLoader, test: bool = False
    ):
        self.model.eval()
        outputs_list = []
        labels_list = []

        with torch.no_grad():
            for data_batch, labels_batch in dataloader:
                data_batch = data_batch.to(self.cf.device)
                outputs = self._model_logits(
                    self.model(data_batch.float(), force_cl=False)
                )
                outputs_list.append(outputs.detach().cpu())
                labels_list.append(labels_batch)

        self.model.train()
        predictions = torch.cat(outputs_list)
        labels = torch.cat(labels_list)
        results = self.evaluation_fn(labels, predictions)
        if test:
            return results, predictions
        return results
