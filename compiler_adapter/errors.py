"""Refusals and delivery failures of the control plugin."""
from __future__ import annotations



class ControlDeliveryError(TimeoutError):
    """A control RPC could not be addressed to, or answered by, every rank.

    A ``TimeoutError`` rather than a plain ``RuntimeError`` so the serving
    loop quarantines the engine and cold boots the tier: a rank that missed
    a collective control request may already be inside a barrier its peers
    will never join, and r21 showed that state never clears on its own. It
    is deliberately not one of ``ENGINE_ANSWERED_ERRORS``, because the
    engine did not answer and refuse -- it never received the request.
    """


class ControlRefusal(ControlDeliveryError):
    """A swap was refused before any scheduler received a control RPC.

    Every rank is still outside ``handle_rpc_request``'s barrier, so the
    route can answer 409 and resume generation. A failure after the swap
    was sent remains a plain :class:`ControlDeliveryError`: the reply may
    be lost after a rank committed, so that engine is untrusted.
    """


class ControlUndelivered(ControlDeliveryError):
    """The channel could not send a control RPC to any rank (#2263).

    Raised before the first send succeeded: a root never announced its
    identity, or the first rank was not routable. No rank entered
    ``handle_rpc_request``, so the candidate is not accountable. The
    engine is still untrusted, because the root that could not be reached
    is a scheduler that is gone or wedged; unlike :class:`ControlRefusal`
    it does not answer 409, which would block the candidate.
    """


class Refused(RuntimeError):
    """This rank cannot take the reload; no rank has changed."""
