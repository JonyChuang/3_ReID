from pathlib import Path
import re

from .bases import BaseImageDataset


class NightDataset(BaseImageDataset):
    def __init__(self, root, name):
        if name not in ('night600', 'nightreid'):
            raise ValueError(f'Unknown nighttime dataset: {name}')
        self.name = name
        root = Path(root)
        folder = root / ('NightReID' if name == 'nightreid' else 'night600')
        if name == 'nightreid' and not folder.is_dir() and (root / 'query').is_dir():
            folder = root
        query = folder / 'query'
        if name == 'night600' and not query.is_dir() and (folder / 'query_3').is_dir():
            query = folder / 'query_3'
        self.train = self._split(folder / 'bounding_box_train', relabel=True)
        self.query = self._split(query)
        gallery = folder / 'bounding_box_test'
        raw_gallery = folder / 'bounding_box_test-528-noDistractors'
        distractors = folder / 'distractor'
        if name == 'nightreid' and not gallery.is_dir() and raw_gallery.is_dir() and distractors.is_dir():
            gallery_rows = self._split(raw_gallery) + self._split(distractors)
            if len({Path(row[0]).name for row in gallery_rows}) != len(gallery_rows):
                raise ValueError('NightReID gallery and distractor filenames overlap')
            self.gallery = sorted(gallery_rows, key=lambda row: Path(row[0]).name)
        else:
            self.gallery = self._split(gallery)
        self.num_train_pids, self.num_train_imgs, self.num_train_cams, self.num_train_vids = self.get_imagedata_info(self.train)
        self.print_dataset_statistics(self.train, self.query, self.gallery)

    def _split(self, folder, relabel=False):
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        nightreid = self.name == 'nightreid'
        pattern = re.compile(r'(\d{4})([LR][123])C' if nightreid else r'(\d{6})_c(\d)')
        cameras = {camera: i for i, camera in enumerate(('L1', 'L2', 'L3', 'R1', 'R2', 'R3'))}
        samples = []
        for path in sorted(folder.glob('*.jpg')):
            match = pattern.search(path.name)
            if match is None:
                raise ValueError(f'Unexpected {self.name} image name: {path}')
            pid_text, camera = match.groups()
            pid = int(pid_text)
            camid = cameras[camera] if nightreid else int(camera) - 1
            max_pid, num_cameras = (7474, 6) if nightreid else (600, 8)
            if not 1 <= pid <= max_pid or not 0 <= camid < num_cameras:
                raise ValueError(f'Unexpected person or camera ID in {self.name}: {path}')
            samples.append((str(path), pid, camid, 1))
        if not samples:
            raise ValueError(f'No images in {folder}')
        if relabel:
            # Preserve the training label IDs produced by the legacy dataset loaders.
            labels = {pid: label for label, pid in enumerate({row[1] for row in samples})}
            samples = [(path, labels[pid], camid, viewid) for path, pid, camid, viewid in samples]
        return samples
