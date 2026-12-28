import logging

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr

from chromatin3d.utils.misc import insulation_score

logger = logging.getLogger("chromatin3d")


# insulation score (take diagonal and average across perpendicular diagonals)
def tad_loss(true_hic_matrices, pred_hic_matrices):
    """batch version"""

    is_true = insulation_score(true_hic_matrices, 100)
    is_pred = insulation_score(pred_hic_matrices, 100)

    return ((is_true - is_pred) ** 2).sum(dim=1)


# compartments loss
def compartments_loss(true_hic_matrices, true_bw, pred_hic_matrices):
    # not hic matrix, positions
    """batch version"""

    def prepare_hic_matrices(hic_matrices):
        hic_matrices = hic_matrices.double()

        hic_matrices = 0.5 * (hic_matrices + hic_matrices.transpose(-1, -2))

        scale = hic_matrices.abs().amax(dim=(-2, -1), keepdim=True)
        hic_matrices = hic_matrices / scale.clamp_min(1e-8)

        return hic_matrices

    def get_pc1(hic_matrices):
        _, eigenvectors = torch.linalg.eigh(hic_matrices)
        return eigenvectors[..., -1]

    with torch.no_grad():
        true_pc1 = get_pc1(prepare_hic_matrices(true_hic_matrices))
        t, _ = pearsonr(true_pc1, true_bw, axis=1)
        true_pc1 = torch.tensor(np.where(t[:, None] < 0, -true_pc1, true_pc1)).to(dtype=true_pc1.dtype)

    pred_pc1 = get_pc1(prepare_hic_matrices(pred_hic_matrices))

    similarity = F.cosine_similarity(true_pc1, pred_pc1)

    return 1.0 - similarity.square()


def density_loss():
    return


def rouse_loss(positions):
    """batch version"""

    diffs = positions[:, 1:, :] - positions[:, :-1, :]

    l = diffs.norm(dim=2)

    return ((l - 1) ** 2).mean(dim=1)


def smoothness_loss(positions):
    """batch version"""

    u = positions[:, 1:-1:, :] - positions[:, :-2, :]
    v = positions[:, 1:-1, :] - positions[:, 2:, :]

    n = (u * v).sum(dim=2)
    d = u.norm(dim=2) * v.norm(dim=2)

    cos_theta = (n / d).clip(min=-1, max=1)

    return ((cos_theta - torch.cos(torch.tensor(torch.pi))) ** 2).mean(dim=1)
