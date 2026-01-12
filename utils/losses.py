import torch

def nrmse_loss(pred, target, eps=1e-8):
    """
    UPS-style nRMSE loss.
    pred, target: (B, X, 1) or (B, X)
    """
    if pred.ndim > 2:
        pred = pred.reshape(pred.shape[0], -1)
        target = target.reshape(target.shape[0], -1)

    err = torch.sqrt(torch.mean((pred - target) ** 2, dim=1))
    denom = torch.sqrt(torch.mean(target ** 2, dim=1)) + eps
    return torch.mean(err / denom)
