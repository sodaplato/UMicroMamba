"""Merge disjoint MEGC LOSO jobs using their sample-level predictions."""
import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, recall_score


def merge_predictions(paths):
    parts = []
    reference = None
    for path in paths:
        path = Path(path)
        if path.is_dir():
            path = path / 'oof_predictions.npz'
        with np.load(path, allow_pickle=False) as archive:
            part = {key: archive[key] for key in archive.files}
        signature = (str(part['fingerprint'].item()), int(part['total_samples']),
                     tuple(part['classes'].tolist()), int(part['seed']),
                     bool(part['seed_per_subject']))
        if reference is not None and signature != reference:
            raise ValueError('Jobs disagree on data, class order, seed or seeding mode')
        reference = signature
        parts.append(part)
    if not parts:
        raise ValueError('No prediction files supplied')
    result = {key: np.concatenate([part[key] for part in parts])
              for key in ('indices', 'logits', 'labels', 'datasets', 'subjects')}
    indices = result['indices']
    if len(np.unique(indices)) != len(indices):
        raise ValueError('Overlapping test samples: a fold/run was supplied twice')
    if not np.array_equal(np.sort(indices), np.arange(reference[1])):
        raise ValueError('Incomplete MEGC coverage: supply all finished fold groups')
    order = np.argsort(indices)
    result = {key: value[order] for key, value in result.items()}
    for key in ('classes', 'fingerprint', 'total_samples', 'seed', 'seed_per_subject'):
        result[key] = parts[0][key]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+', help='Run directories or oof_predictions.npz paths')
    parser.add_argument('--output', required=True, help='Destination .npz file')
    args = parser.parse_args()
    result = merge_predictions(args.runs)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **result)
    print('\n'.join(metric_lines(result)))


def metric_lines(result):
    predictions = result['logits'].argmax(axis=1)
    for name in ['total', *np.unique(result['datasets']).tolist()]:
        mask = np.ones(len(predictions), dtype=bool) if name == 'total' else result['datasets'] == name
        truth, predicted = result['labels'][mask], predictions[mask]
        classes = np.arange(len(result['classes']))
        yield (f'{name}: samples={mask.sum()}, subjects={len(np.unique(result["subjects"][mask]))}, '
              f'ACC={(truth == predicted).mean():.6f}, '
              f'UF1={f1_score(truth, predicted, labels=classes, average="macro", zero_division=0):.6f}, '
              f'UAR={recall_score(truth, predicted, labels=classes, average="macro", zero_division=0):.6f}')


if __name__ == '__main__':
    main()
