"""Calibration, selective prediction, and failure-detection metrics."""

import torch
import torch.nn.functional as F


def confidence(logits: torch.Tensor, temperature: float = 1.0):
    """Return max calibrated softmax probability and predicted class indices."""
    probabilities = (logits / temperature).softmax(dim=1)
    conf, prediction = probabilities.max(dim=1)
    return conf, prediction


def expected_calibration_error(
    conf: torch.Tensor, correct: torch.Tensor, bins: int = 15
) -> float:
    """Average gap between predicted confidence and observed accuracy."""
    conf = conf.float()
    correct = correct.float()
    edges = torch.linspace(0.0, 1.0, bins + 1, device=conf.device)
    error = 0.0
    for index in range(bins):
        lower, upper = edges[index], edges[index + 1]
        if index == 0:
            mask = (conf >= lower) & (conf <= upper)
        else:
            mask = (conf > lower) & (conf <= upper)
        if mask.sum() == 0:
            continue
        weight = mask.float().mean()
        gap = (conf[mask].mean() - correct[mask].mean()).abs()
        error += (weight * gap).item()
    return error


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Single scalar T minimising validation NLL; the standard cheap calibration."""
    logits_cpu = logits.detach().cpu()
    labels_cpu = labels.detach().cpu()
    log_temperature = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.1, max_iter=100)

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(logits_cpu / log_temperature.exp(), labels_cpu)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_temperature.exp().item())


def risk_coverage(conf: torch.Tensor, correct: torch.Tensor):
    """Return coverage and cumulative accepted accuracy ordered by confidence."""
    order = torch.argsort(conf, descending=True)
    sorted_correct = correct[order].float()
    running = torch.cumsum(sorted_correct, 0) / torch.arange(
        1, len(sorted_correct) + 1, dtype=torch.float32, device=sorted_correct.device
    )
    coverage = torch.arange(
        1, len(sorted_correct) + 1, dtype=torch.float32, device=sorted_correct.device
    ) / len(sorted_correct)
    return coverage.cpu().numpy(), running.cpu().numpy()


def threshold_for_coverage(conf: torch.Tensor, coverage: float) -> float:
    """Return confidence threshold yielding approximately the target coverage."""
    count = max(1, int(coverage * len(conf)))
    return torch.sort(conf, descending=True).values[count - 1].item()


def apply_threshold(conf: torch.Tensor, correct: torch.Tensor, threshold: float):
    """Evaluate realized coverage and accuracy on accepted inputs."""
    kept = conf >= threshold
    coverage = kept.float().mean().item()
    if kept.sum() == 0:
        return coverage, float("nan")
    return coverage, correct[kept].float().mean().item()


def aurc(conf: torch.Tensor, correct: torch.Tensor) -> float:
    """Area under the risk-coverage curve (lower is better)."""
    if len(conf) == 0:
        return float("nan")
    order = torch.argsort(conf.float(), descending=True)
    errors = 1.0 - correct[order].float()
    k = torch.arange(1, len(errors) + 1, dtype=torch.float32, device=errors.device)
    risk_k = torch.cumsum(errors, dim=0) / k
    return float(risk_k.mean().item())


def failure_auroc(conf: torch.Tensor, correct: torch.Tensor) -> float:
    """AUROC of confidence separating correct (1) vs wrong (0) predictions.

    Computed via Mann-Whitney U with tie-averaged ranks so no external
    dependency is needed. Returns NaN if all inputs are correct or all wrong.
    """
    conf_f = conf.detach().float().cpu()
    correct_b = (correct.detach().cpu() > 0.5)
    n_pos = int(correct_b.sum().item())
    n_neg = int((~correct_b).sum().item())
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = torch.argsort(conf_f)
    sorted_conf = conf_f[order]
    sorted_pos = correct_b[order]

    _, counts = torch.unique_consecutive(sorted_conf, return_counts=True)
    starts = torch.cumsum(counts, dim=0) - counts
    avg_ranks = starts.float() + (counts.float() + 1.0) / 2.0
    ranks = torch.repeat_interleave(avg_ranks, counts)

    sum_pos_ranks = ranks[sorted_pos].sum().item()
    u_stat = sum_pos_ranks - n_pos * (n_pos + 1) / 2.0
    return float(u_stat / (n_pos * n_neg))
