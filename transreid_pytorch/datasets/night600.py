"""Use the prepared Night600 split with the standard ReID evaluator."""

from pathlib import Path
import re

from .bases import BaseImageDataset


def night600_splits(root, *parts):
    root = Path(root) / 'night600'
    names = {'train': 'bounding_box_train', 'query': 'query', 'gallery': 'bounding_box_test'}
    splits = {}
    for part in parts:
        directory = root / names[part]
        records = []
        for path in sorted(directory.glob('*.jpg')):
            match = re.fullmatch(r'(\d{6})_c([1-8])_\d+\.jpg', path.name)
            if not match:
                raise ValueError(f'Unexpected Night600 filename: {path.name}')
            pid, camera = map(int, match.groups())
            if not 1 <= pid <= 600:
                raise ValueError(f'Invalid Night600 identity in {path.name}')
            records.append((str(path), pid, camera - 1, 1))
        if not records:
            raise FileNotFoundError(f'No Night600 images under {directory}')
        splits[part] = records
    if 'train' in splits:
        train_ids = {row[1] for row in splits['train']}
        test_ids = {row[1] for name, rows in splits.items() if name != 'train' for row in rows}
        if train_ids & test_ids:
            raise ValueError('Night600 train and test identities overlap.')
    return splits


class Night600(BaseImageDataset):
    def __init__(self, root='', verbose=True):
        data = night600_splits(root, 'train', 'query', 'gallery')
        labels = {pid: label for label, pid in enumerate(sorted({row[1] for row in data['train']}))}
        self.train = [(path, labels[pid], cam, view) for path, pid, cam, view in data['train']]
        self.query, self.gallery = data['query'], data['gallery']
        self.num_train_pids, self.num_train_imgs, self.num_train_cams, self.num_train_vids = self.get_imagedata_info(self.train)
        if verbose:
            self.print_dataset_statistics(self.train, self.query, self.gallery)
