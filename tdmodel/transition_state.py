"""Read-only checkpoint features from GRU gradients and existing AdamW moments.

Gradients are the last update's clipped gradients. Adam update features describe
the bias-corrected adaptive direction, before learning rate and decoupled weight
decay; they are not a probe update. Call immediately after training, since model
checkpoints do not retain parameter.grad. No forward pass, RNG, or optimizer
mutation is performed.
"""
from __future__ import annotations

import math
import numpy as np


GRAD_FEATURES = ("grad_rms", "grad_abs_mean", "grad_preclip_global_norm",
                 "grad_recurrent_energy_fraction", "grad_parameter_cosine", "grad_to_parameter_norm")
ADAM_FEATURES = ("adam_m_rms", "adam_v_mean", "adam_update_rms",
                 "adam_update_grad_cosine", "adam_update_to_parameter_norm", "adam_m_grad_cosine")


def _array(tensor):
    values = np.array(tensor.detach().cpu().numpy(), dtype=np.float64, copy=True).reshape(-1)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite parameter, gradient or optimizer moment")
    return values


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator > 0 else 0.


def _cosine(left, right):
    return float(np.clip(_ratio(np.dot(left, right), np.linalg.norm(left)*np.linalg.norm(right)), -1., 1.))


def measure(obj):
    """Return twelve finite floats from one already-trained GRU engine.

    All trainable parameters must have a gradient and Adam state from the current
    step. Zero-vector ratios and cosines are defined as zero. No future labels,
    companion runs, validation batches, or randomness are accessed.
    """
    if type(obj.step) is not int or obj.step <= 0 or not obj.telemetry:
        raise ValueError("State measurement requires at least one completed training update")
    settings = {}
    for group in obj.optimizer.param_groups:
        if group.get("amsgrad", False):
            raise ValueError("Only the trainer's standard AdamW state is supported")
        beta1, beta2 = group["betas"]
        eps = group["eps"]
        if not (0 <= beta1 < 1 and 0 <= beta2 < 1 and math.isfinite(eps) and eps > 0):
            raise ValueError("Invalid Adam hyperparameters")
        for parameter in group["params"]:
            if id(parameter) in settings:
                raise ValueError("Parameter appears in multiple optimizer groups")
            settings[id(parameter)] = (beta1, beta2, eps)
    gradients, parameters, moments, variances, updates = [], [], [], [], []
    recurrent_energy, recurrent_count = 0., 0
    for name, parameter in obj.model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.grad is None or id(parameter) not in settings:
            raise ValueError("Missing current gradient or optimizer parameter; measure before restoring a checkpoint")
        state = obj.optimizer.state.get(parameter, {})
        if not {"step", "exp_avg", "exp_avg_sq"} <= state.keys():
            raise ValueError("Missing Adam moments")
        step = float(state["step"])
        if not math.isfinite(step) or step != obj.step:
            raise ValueError("Adam moments do not belong to the current completed update")
        p, g = _array(parameter), _array(parameter.grad)
        m, v = _array(state["exp_avg"]), _array(state["exp_avg_sq"])
        if not (p.shape == g.shape == m.shape == v.shape) or (v < 0).any():
            raise ValueError("Invalid Adam moment shape or negative second moment")
        beta1, beta2, eps = settings[id(parameter)]
        update = (m/(1-beta1**step)) / (np.sqrt(v/(1-beta2**step))+eps)
        parameters.append(p); gradients.append(g); moments.append(m); variances.append(v); updates.append(update)
        if name.startswith("recurrent."):
            recurrent_energy += float(np.dot(g, g))
            recurrent_count += g.size
    if not gradients or not recurrent_count:
        raise ValueError("Expected trained parameters including the GRU recurrent group")
    p, g, m, v, update = (np.concatenate(values) for values in (parameters, gradients, moments, variances, updates))
    gn, pn, un = np.linalg.norm(g), np.linalg.norm(p), np.linalg.norm(update)
    preclip = obj.telemetry[-1]["gradient_norm"]
    if isinstance(preclip, bool) or not isinstance(preclip, (int, float)) or not math.isfinite(preclip) or preclip < 0:
        raise ValueError("Invalid recorded preclip gradient norm")
    result = {
        "grad_rms": float(gn/math.sqrt(g.size)), "grad_abs_mean": float(np.abs(g).mean()),
        "grad_preclip_global_norm": float(preclip),
        "grad_recurrent_energy_fraction": _ratio(recurrent_energy, gn*gn),
        "grad_parameter_cosine": _cosine(g, p), "grad_to_parameter_norm": _ratio(gn, pn),
        "adam_m_rms": float(np.linalg.norm(m)/math.sqrt(m.size)), "adam_v_mean": float(v.mean()),
        "adam_update_rms": float(un/math.sqrt(update.size)), "adam_update_grad_cosine": _cosine(update, g),
        "adam_update_to_parameter_norm": _ratio(un, pn), "adam_m_grad_cosine": _cosine(m, g),
    }
    if not all(math.isfinite(value) for value in result.values()):
        raise ValueError("Nonfinite derived checkpoint feature")
    return result
