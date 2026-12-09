"""Output-space watermark losses and joint optimization objective."""
import torch
import torch.nn.functional as F
from .response import paired_response, carrier_response

OUTPUT_LOSS_TYPES = {"hinge", "softplus"}

def signed_response(response, bit):
    target_sign = 1.0 if int(bit) == 1 else -1.0
    return target_sign * response


def signed_hinge_loss(response, bit, margin, device):
    signed_value = signed_response(response, bit)
    margin_tensor = torch.as_tensor(
        margin,
        dtype=response.dtype,
        device=response.device,
    )
    return F.relu(margin_tensor - signed_value)


def signed_softplus_loss(response, bit, margin, smooth_tau):
    """Smooth margin loss with a non-zero gradient near and above the margin.

    tau * softplus((margin - signed_response) / tau) approaches the hinge
    loss as tau approaches zero, while avoiding an abrupt zero-gradient region.
    """
    if smooth_tau <= 0:
        raise ValueError(f"smooth_tau must be positive, got {smooth_tau}.")
    signed_value = signed_response(response, bit)
    margin_tensor = torch.as_tensor(
        margin,
        dtype=response.dtype,
        device=response.device,
    )
    tau_tensor = torch.as_tensor(
        smooth_tau,
        dtype=response.dtype,
        device=response.device,
    )
    return tau_tensor * F.softplus(
        (margin_tensor - signed_value) / tau_tensor
    )


def output_bit_loss(
    response,
    bit,
    margin,
    loss_type="hinge",
    smooth_tau=0.001,
):
    loss_type = str(loss_type).strip().lower()
    if loss_type not in OUTPUT_LOSS_TYPES:
        raise ValueError(
            f"Invalid output loss type {loss_type!r}; expected one of "
            f"{sorted(OUTPUT_LOSS_TYPES)}."
        )
    if loss_type == "hinge":
        return signed_hinge_loss(
            response,
            bit,
            margin,
            response.device,
        )
    return signed_softplus_loss(
        response,
        bit,
        margin,
        smooth_tau,
    )


def aggregate_bit_losses(losses, worst_topk=0, worst_weight=0.0):
    """Blend the mean loss with the mean of the currently worst bits."""
    if not losses:
        raise ValueError("aggregate_bit_losses requires at least one loss.")
    if not 0.0 <= float(worst_weight) <= 1.0:
        raise ValueError(
            f"worst_weight must be in [0, 1], got {worst_weight}."
        )

    stacked = torch.stack(losses)
    mean_loss = stacked.mean()
    k = min(max(int(worst_topk), 0), int(stacked.numel()))
    if k <= 0 or float(worst_weight) <= 0.0:
        return mean_loss

    worst_mean = torch.topk(
        stacked,
        k=k,
        largest=True,
        sorted=False,
    ).values.mean()
    weight = float(worst_weight)
    return (1.0 - weight) * mean_loss + weight * worst_mean


def watermark_loss(scores, bits, margin):
    """Vectorized mean signed hinge loss, as in the DTFormer embedding path."""
    r = paired_response(scores)
    bits = torch.as_tensor(bits, device=r.device, dtype=r.dtype)
    if r.shape != bits.shape or r.numel() == 0:
        raise ValueError("Expected aligned, nonempty score rows and bits")
    if not torch.all((bits == 0) | (bits == 1)):
        raise ValueError("Bits must be binary")
    return torch.relu(margin - (2 * bits - 1) * r).mean()


def carrier_watermark_loss(predict, carriers, margin, *, loss_type="hinge",
                           smooth_tau=0.001, worst_topk=0, worst_weight=0.0):
    """Snapshot output-loss variant with optional original loss aggregation."""
    carriers = list(carriers)
    responses = [carrier_response(predict, item) for item in carriers]
    losses = [output_bit_loss(r, item["bit"], margin, loss_type, smooth_tau)
              for r, item in zip(responses, carriers)]
    return aggregate_bit_losses(losses, worst_topk, worst_weight), responses


def joint_loss(task_loss, wm_loss, wm_weight):
    return task_loss + wm_weight * wm_loss
