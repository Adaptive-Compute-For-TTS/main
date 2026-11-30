"""Reuse the common first velocity evaluation with exact NFE accounting."""
from __future__ import annotations

import torch


def probe_and_integrate(velocity,noise,nfe,integrate,observer):
    """Observer can select steps after one common evaluation, before updates.

    Returning None retains the requested budget. The cached t=0 value is used
    by the original Euler implementation, so physical evaluations equal NFE.
    """
    physical=0
    def counted(t,z):
        nonlocal physical
        physical+=1
        return velocity(t,z)
    initial=counted(noise.new_tensor(0.),noise)
    selected=observer(noise,initial)
    selected=nfe if selected is None else selected
    if type(selected) is not int or selected<1:raise ValueError('Probe callback must return a positive integer or None')
    used=False
    def cached(t,z):
        nonlocal used
        if not used:
            if float(t)!=0. or z is not noise:raise RuntimeError('Euler did not request the original t=0 state first')
            used=True
            return initial
        return counted(t,z)
    result=integrate(cached,noise,selected)
    if not used or physical!=selected:raise RuntimeError('Cached first evaluation changed the actual NFE count')
    return result,selected,physical
