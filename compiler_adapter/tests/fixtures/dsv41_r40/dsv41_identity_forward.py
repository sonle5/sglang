"""Return-transparent R40 identity forward for DeepSeek V4.1.

R40 engine control saves the bound stock forward on every rank at
``BASELINE_FORWARD_ATTR`` before installing this function as
``model.forward``. Teardown restores that exact saved object and recaptures
the graphs.

The candidate deliberately does not own graph recapture or teardown. It calls
the stock forward with the served signature and returns its result unchanged,
including PP and DSPARK/MTP structure.
"""

BASELINE_FORWARD_ATTR = "_nexusprof_baseline_forward"


def forward(
    model,
    input_ids,
    positions,
    forward_batch,
    input_embeds=None,
    pp_proxy_tensors=None,
):
    baseline_forward = getattr(model, BASELINE_FORWARD_ATTR)
    return baseline_forward(
        input_ids,
        positions,
        forward_batch,
        input_embeds,
        pp_proxy_tensors,
    )
