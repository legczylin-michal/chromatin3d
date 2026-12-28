import logging

import pandas as pd
import torch
from tqdm import tqdm
import numpy as np

from chromatin3d.utils.conversions import normalise, pos_2_hic
from chromatin3d.utils.losses import tad_loss, compartments_loss, rouse_loss, smoothness_loss
from chromatin3d.utils.metrics import heatmap_correlation_metric, linker_length_metric, persistence_length_metric

logger = logging.getLogger("chromatin3d")

torch.autograd.set_detect_anomaly(True)


def train(model, optim, train_loader, valid_loader, binsize, num_epochs, num_repeats, patience=3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.to(device)

    history_losses = {"tad": [], "compartments": [], "rouse": [], "smoothness": [], "total": []}
    history_metrics = {"heatmap_correlation": [], "linker_length_mean": [], "linker_length_std": [], "persistence_length": []}

    patience_counter = 0
    for epoch in tqdm(range(num_epochs)):
        if patience_counter >= patience:
            logger.debug("Patience triggered. End of learning")
            break

        ## training phase
        model.train()

        # accumulated losses in one epoch
        tad_a_l = 0
        compartments_a_l = 0
        rouse_a_l = 0
        smoothness_a_l = 0
        total_a_l = 0

        # iterate over batches
        for input_hic, input_bw in train_loader:
            input_hic = input_hic.to(device)
            optim.zero_grad()

            # losses in one batch
            rouse_l = 0
            smoothness_l = 0

            # generate several 3D structures
            hic = []
            for _ in range(num_repeats):
                outputs = model(input_hic)

                hic.append(pos_2_hic(outputs))

                rouse_l += rouse_loss(outputs)
                smoothness_l += smoothness_loss(outputs)
            hic = torch.stack(hic).mean(dim=0)

            # averaged losses in one batch
            tad_l = tad_loss(normalise(input_hic), normalise(hic)).mean()
            compartments_l = compartments_loss(normalise(input_hic), input_bw, normalise(hic)).mean()
            rouse_l = (rouse_l / num_repeats).mean()
            smoothness_l = (smoothness_l / num_repeats).mean()

            # total loss to be optimised, convex combination
            s = 1 / (1 + (30000 / binsize)**3)
            w_eig = 2 * s
            w_ins = max(2 * (1 - s), 0.25)

            coef = {"tad_l": w_ins, "compartments_l": w_eig, "rouse_l": 0.5, "smoothness_l": 0.5}
            coef_norm = torch.tensor(list(coef.values())).norm()
            for key, value in coef.items():
                coef[key] = value / coef_norm

            total_l = coef["tad_l"] * tad_l + coef["compartments_l"] * compartments_l + coef["rouse_l"] * rouse_l + coef["smoothness_l"] * smoothness_l

            total_l.backward()

            optim.step()

            # update accumulated losses
            tad_a_l += tad_l.item()
            compartments_a_l += compartments_l.item()
            rouse_a_l += rouse_l.item()
            smoothness_a_l += smoothness_l.item()
            total_a_l += total_l.item()

        # update history of losses
        history_losses["tad"].append(tad_a_l / len(train_loader))
        history_losses["compartments"].append(compartments_a_l / len(train_loader))
        history_losses["rouse"].append(rouse_a_l / len(train_loader))
        history_losses["smoothness"].append(smoothness_a_l / len(train_loader))
        history_losses["total"].append(total_a_l / len(train_loader))

        ## validation phase
        model.eval()

        # accumulated metrics in one epoch
        heatmap_correlation_a_m = 0
        linker_length_mean_a_m = 0
        linker_length_std_a_m = 0
        persistence_length_a_m = 0

        # no learning occurs
        with torch.no_grad():
            # iterate over batches
            for input_hic, input_bw in valid_loader:
                input_hic = input_hic.to(device)

                # metrics in one batch
                linker_length_mean_m = 0
                linker_length_std_m = 0
                persistence_length_m = 0

                # generate several 3D structures
                hic = []
                for _ in range(num_repeats):
                    outputs = model(input_hic)

                    hic.append(pos_2_hic(outputs))

                    mean, std = linker_length_metric(outputs)
                    linker_length_mean_m += mean
                    linker_length_std_m += std
                    persistence_length_m += persistence_length_metric(outputs)
                hic = torch.stack(hic).mean(dim=0)

                # averaged metrics in one batch
                heatmap_correlation_m = heatmap_correlation_metric(input_hic, hic).mean()
                linker_length_mean_m = (linker_length_mean_m / num_repeats).mean()
                linker_length_std_m = (linker_length_std_m / num_repeats).mean()
                persistence_length_m = (persistence_length_m / num_repeats).mean()

                # update accumulated metrics
                heatmap_correlation_a_m += heatmap_correlation_m.item()
                linker_length_mean_a_m += linker_length_mean_m.item()
                linker_length_std_a_m += linker_length_std_m.item()
                persistence_length_a_m += persistence_length_m.item()

        # update history of metrics
        history_metrics["heatmap_correlation"].append(heatmap_correlation_a_m / len(valid_loader))
        history_metrics["linker_length_mean"].append(linker_length_mean_a_m / len(valid_loader))
        history_metrics["linker_length_std"].append(linker_length_std_a_m / len(valid_loader))
        history_metrics["persistence_length"].append(persistence_length_a_m / len(valid_loader))

    return pd.DataFrame(history_losses), pd.DataFrame(history_metrics)
