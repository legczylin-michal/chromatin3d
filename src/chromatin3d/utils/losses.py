import logging

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr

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


# decay along from diagonal
def data_loss_decay(true_hic_matrices, pred_hic_matrices):
    """batch version"""

    n = true_hic_matrices.size()[1]

    true_prof = torch.stack([torch.diagonal(true_hic_matrices, offset=d, dim1=1, dim2=2).mean(dim=1) for d in range(n)], dim=1)
    pred_prof = torch.stack([torch.diagonal(pred_hic_matrices, offset=d, dim1=1, dim2=2).mean(dim=1) for d in range(n)], dim=1)

    return ((torch.log(1 + true_prof) - torch.log(1 + pred_prof)) ** 2).mean(dim=1)


# insulation score (take diagonal and average across perpendicular diagonals)
def data_loss_insulation_score(true_hic_matrices, pred_hic_matrices):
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


# def make_loop_kernel(size=9, center_size=3):
#     kernel = torch.zeros(size, size)
#
#     r = size // 2
#     c = center_size // 2
#
#     # Positive centre
#     kernel[r - c:r + c + 1, r - c:r + c + 1] = 1.0
#
#     # Negative surrounding background
#     center_mask = kernel.bool()
#     kernel[~center_mask] = -1.0
#
#     # Normalise both regions to represent averages
#     kernel[center_mask] /= center_mask.sum()
#     kernel[~center_mask] /= (~center_mask).sum()
#
#     return kernel[None, :, :]
#
#
# def loop_response(matrix, kernel):
#     pad = kernel.shape[-1] // 2
#
#     # Reflect padding avoids artificial zero-valued borders
#     matrix = F.pad(matrix, (pad, pad, pad, pad), mode="reflect")
#
#     return F.conv2d(matrix, kernel)
#
#
# # implement (convolution)
# def loops_loss(true_hic_matrices, pred_hic_matrices):
#     """batch version"""
#
#     kernel = make_loop_kernel(size=9, center_size=3)
#
#     target_response = loop_response(true_hic_matrices, kernel)
#     pred_response = loop_response(pred_hic_matrices, kernel)
#
#     return F.mse_loss(target_response, pred_response)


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
