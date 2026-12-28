import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pyBigWig
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader, Subset

logger = logging.getLogger("chromatin3d")


def cut_hic(path2hic, path2bw, chrom, binsize, number_of_samples):
    p2hic = Path(path2hic).absolute()
    p2bw = Path(path2bw).absolute()

    target_path = p2hic.parent / p2hic.stem
    target_path_hic = target_path / "hic"
    target_path_bw = target_path / "bw"

    target_path.mkdir(exist_ok=True)
    target_path_hic.mkdir(exist_ok=True)
    target_path_bw.mkdir(exist_ok=True)

    df = pd.read_table(p2hic, header=None)
    df.columns = ["source", "target", "count"]

    rng = np.random.default_rng()

    pairs = set()

    for _ in range(number_of_samples):
        index = rng.integers(min(df["source"].min(), df["target"].min()), max(df["source"].max(), df["target"].max()) - 576 * binsize)

        pairs.add((index.item(), (index + 576 * binsize).item()))

    bw = pyBigWig.open(p2bw)

    for i, (a, b) in enumerate(pairs):
        frame = df[(df["source"] >= a) & (df["target"] <= b)]

        frame["source"] //= binsize
        frame["target"] //= binsize

        min_v = min(frame["source"].min(), frame["target"].min())

        frame["source"] -= min_v
        frame["target"] -= min_v

        result = np.zeros(shape=(576, 576), dtype=np.float32)

        for j in range(len(frame)):
            result[frame["source"].iloc[j], frame["target"].iloc[j]] = int(frame["count"].iloc[j])
            result[frame["target"].iloc[j], frame["source"].iloc[j]] = int(frame["count"].iloc[j])

        values = []
        for start in range(a, b, binsize):
            end = min(start + binsize, b)

            mean_value = bw.stats(chrom, start, end, type="mean", exact=True)[0]

            values.append(mean_value)

        np.save(target_path_bw  / f"{p2hic.stem}_bw_{i}", values)
        np.save(target_path_hic / f"{p2hic.stem}_hic_{i}", result)

    bw.close()

    return


class HiCDataset(Dataset):
    def __init__(self, p_root_path):
        self.__root_path = Path(p_root_path).absolute()

        self.__filepaths_hic = []
        self.__filepaths_bw = []

        if self.__root_path.is_dir():
            hic_folder = self.__root_path / "hic"
            bw_folder = self.__root_path / "bw"

            self.__filepaths_hic = list(hic_folder.iterdir())
            self.__filepaths_bw = list(bw_folder.iterdir())

            assert len(self.__filepaths_hic) == len(self.__filepaths_bw)

        return

    def __len__(self):
        return len(self.__filepaths_hic)

    def __getitem__(self, index: int):
        return torch.tensor(np.load(self.__filepaths_hic[index])), torch.tensor(np.load(self.__filepaths_bw[index]))


def split(p_root_path, random_state=None):
    dataset = HiCDataset(p_root_path)

    indices = list(range(len(dataset)))

    train_indices, valid_indices = train_test_split(indices, train_size=0.7, random_state=random_state, shuffle=True)

    train_dataset = Subset(dataset, train_indices)
    valid_dataset = Subset(dataset, valid_indices)

    train_dataloader = DataLoader(train_dataset, batch_size=10, shuffle=True)
    valid_dataloader = DataLoader(valid_dataset, batch_size=10, shuffle=True)

    return train_dataloader, valid_dataloader


if __name__ == "__main__":
    cut_hic(
        '/home/michael/Science/Studies/masters/thesis/chromatin3d/data/ENCFF216QQM/ENCFF216QQM_chr1_250kbp.txt',
        "/home/michael/Science/Studies/masters/thesis/chromatin3d/data/ENCFF216QQM/ENCFF220LEI.bigWig",
        "chr1", 250000, 10)

    pass
