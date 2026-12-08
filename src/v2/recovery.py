"""Reference recovery for one transient fault; assumes trusted fault-free replay."""
from .instrumentation import run

def verify_and_recover(adapter, x, observed_logits, verify: bool):
    """If selected, return replay logits; otherwise return observed logits.

    Does not detect persistent faults or certify replay correctness. Caller is
    responsible for a validated verification decision and safe input retention.
    """
    adapter.validate_input(x)
    observed=adapter.logits(observed_logits)
    if not verify: return observed,False
    replay,_=run(adapter.model,(x,),modules=adapter.sites)
    return adapter.logits(replay),True
