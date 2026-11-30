"""Offline policy benchmark using the existing WatAI scheduler/Euler executor.

This connects a frozen predictor to experimental generation. It is not Tony's
production worker integration, and new trajectories need their own quality review.
"""
from __future__ import annotations


def generate_policy(runtime, predictor, *, mode, text, executor=None, threshold=None, **kwargs):
    from adaptive_nfe.fixed_nfe import generate_fixed_nfe, _RecordingExecutor
    from adaptive_nfe.scheduler import Scheduler
    if mode not in ('fixed_32', 'fixed_4', 'adaptive'):
        raise ValueError('Unknown generation policy')
    if mode != 'adaptive':
        result = generate_fixed_nfe(runtime, nfe=32 if mode == 'fixed_32' else 4,
                                    executor=executor, text=text, **kwargs)
        return {'output': result.output, 'nfe_per_patch': result.nfe_per_patch, 'decisions': []}
    if getattr(runtime.model, '_optimize_enabled', False):
        raise ValueError('Experimental benchmark requires the eager executor')
    if executor is None:
        from adaptive_nfe.executor import Executor
        executor = Executor(runtime.model)

    class PredictorScheduler(Scheduler):
        def __init__(self):
            super().__init__()
            self.decisions = []

        def choose_nfe(self, info):
            decision = predictor.recommend(text, info.patch_index, experimental=True, threshold=threshold)
            self.decisions.append(decision)
            return decision['nfe']

    scheduler = PredictorScheduler()
    recording = _RecordingExecutor(executor)
    model = runtime.model
    saved = (model.nfe_scheduler, model.dit_executor)
    model.nfe_scheduler, model.dit_executor = scheduler, recording
    try:
        output = runtime.generate(text=text, num_steps=32, **kwargs)
    finally:
        model.nfe_scheduler, model.dit_executor = saved
    schedule = [h['nfe'] for h in scheduler.history]
    if not schedule or recording.calls != schedule:
        raise RuntimeError('Predictor scheduler and actual executor budgets disagree')
    return {'output': output, 'nfe_per_patch': schedule, 'decisions': scheduler.decisions}
