"""Resolve a UI scheduler choice into what the sampling pipeline must do.

A scheduler name in the UI can mean two things at once: which model-sampling
patch the UNet needs (LCM, TCD, EDM) and which sigma schedule to step through.
`resolve_scheduler` separates the two.

`automatic` mirrors the "Automatic" schedule type of AUTOMATIC1111 webui: the
schedule comes from the sampler. The table below follows A1111's
`samplers_k_diffusion` defaults; samplers it does not list fall back to
`normal`, which is A1111's `model_wrap.get_sigmas` (timesteps spaced linearly
from the last to the first). For the LCM sampler that fallback runs on the
LCM-distilled timestep grid, so it differs from this repo's `lcm` scheduler,
which pairs the same patch with `sgm_uniform` spacing.
"""
from dataclasses import dataclass
from enum import Enum

AUTOMATIC_SCHEDULER = 'automatic'


class ModelSamplingPatch(Enum):
    """Model-sampling patch a scheduler choice requires on the UNet."""
    NONE = 'none'
    LCM = 'lcm'
    TCD = 'tcd'
    EDM_PLAYGROUND_V2_5 = 'edm_playground_v2.5'


@dataclass(frozen=True)
class ResolvedScheduler:
    sigma_schedule: str
    model_sampling_patch: ModelSamplingPatch = ModelSamplingPatch.NONE


_PATCHING_SCHEDULERS = {
    'lcm': ResolvedScheduler('sgm_uniform', ModelSamplingPatch.LCM),
    'tcd': ResolvedScheduler('sgm_uniform', ModelSamplingPatch.TCD),
    'edm_playground_v2.5': ResolvedScheduler('karras', ModelSamplingPatch.EDM_PLAYGROUND_V2_5),
}

_AUTOMATIC_FALLBACK = ResolvedScheduler('normal')

_AUTOMATIC_BY_SAMPLER = {
    'dpmpp_2m': ResolvedScheduler('karras'),
    'dpmpp_sde': ResolvedScheduler('karras'),
    'dpmpp_sde_gpu': ResolvedScheduler('karras'),
    'dpmpp_2s_ancestral': ResolvedScheduler('karras'),
    'dpm_2': ResolvedScheduler('karras'),
    'dpm_2_ancestral': ResolvedScheduler('karras'),
    'restart': ResolvedScheduler('karras'),
    'dpmpp_2m_sde': ResolvedScheduler('exponential'),
    'dpmpp_2m_sde_gpu': ResolvedScheduler('exponential'),
    'dpmpp_3m_sde': ResolvedScheduler('exponential'),
    'dpmpp_3m_sde_gpu': ResolvedScheduler('exponential'),
    'lcm': ResolvedScheduler('normal', ModelSamplingPatch.LCM),
    # A1111 has no TCD sampler; keep this repo's own TCD pairing.
    'tcd': _PATCHING_SCHEDULERS['tcd'],
}


def resolve_scheduler(sampler_name: str, scheduler_name: str) -> ResolvedScheduler:
    """Return the sigma schedule and model-sampling patch for a UI selection.

    Never raises: a scheduler name this module does not know is passed through
    unchanged as the sigma schedule, and the sigma calculator rejects it there.
    """
    if scheduler_name == AUTOMATIC_SCHEDULER:
        return _AUTOMATIC_BY_SAMPLER.get(sampler_name, _AUTOMATIC_FALLBACK)
    return _PATCHING_SCHEDULERS.get(scheduler_name, ResolvedScheduler(scheduler_name))
