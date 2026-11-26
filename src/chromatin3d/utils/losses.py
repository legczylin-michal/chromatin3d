import logging

import torch
import torch.nn.functional as F
# import torchsort
from torchmetrics.image import StructuralSimilarityIndexMeasure

from chromatin3d.utils.misc import insulation_score

logger = logging.getLogger("chromatin3d")


# def data_loss_soft_rank(true_hic_matrices, pred_hic_matrices):
#     """ batch version """
#
#     # soft rank, so loss is differentiable
#     r_x = torchsort.soft_rank(true_hic_matrices.flatten(start_dim=1), regularization_strength=0.1)
#     r_y = torchsort.soft_rank(pred_hic_matrices.flatten(start_dim=1), regularization_strength=0.1)
#
#     # calculating pearson correlation on ranks
#     r_x -= r_x.mean(dim=1, keepdim=True)
#     r_y -= r_y.mean(dim=1, keepdim=True)
#
#     n = (r_x * r_y).sum(dim=1, keepdim=True)
#     d = r_x.norm(dim=1, keepdim=True) * r_y.norm(dim=1, keepdim=True)
#
#     return (1 - n / (d + 1e-8)).flatten()


def data_loss_ssim(true_hic_matrices, pred_hic_matrices):
    """batch version"""

    ssim = StructuralSimilarityIndexMeasure(data_range=None, reduction=None)

    r = 1 - ssim(pred_hic_matrices.unsqueeze(1), true_hic_matrices.unsqueeze(1))

    logger.debug(f"SSIM: {r}")

    return r


# insulation score (take diagonal and average across perpendicular diagonals)
def data_loss_insulation_score(true_hic_matrices, pred_hic_matrices):
    """batch version"""

    is_true = insulation_score(true_hic_matrices, 100)
    is_pred = insulation_score(pred_hic_matrices, 100)

    return ((is_true - is_pred) ** 2).sum(dim=1)


# decay along from diagonal
def data_loss_decay(true_hic_matrices, pred_hic_matrices):
    """batch version"""

    n = true_hic_matrices.size()[1]

    true_prof = torch.stack([torch.diagonal(true_hic_matrices, offset=d, dim1=1, dim2=2).mean(dim=1) for d in range(n)],
                            dim=1)
    pred_prof = torch.stack([torch.diagonal(pred_hic_matrices, offset=d, dim1=1, dim2=2).mean(dim=1) for d in range(n)],
                            dim=1)

    return ((torch.log(1 + true_prof) - torch.log(1 + pred_prof)) ** 2).mean(dim=1)


# SVD ranking?
def data_loss_svd(true_hic_matrices, pred_hic_matrices):
    """batch version"""

    return torch.Tensor([0])


# implement (convolution)
def loops_loss(true_hic_matrices, pred_positions):
    """batch version"""

    return torch.Tensor([0])


# compartments loss
def compartments_loss(true_hic_matrices, pred_hic_matrices):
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
    pred_pc1 = get_pc1(prepare_hic_matrices(pred_hic_matrices))

    similarity = F.cosine_similarity(true_pc1, pred_pc1)

    return 1.0 - similarity.square()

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
