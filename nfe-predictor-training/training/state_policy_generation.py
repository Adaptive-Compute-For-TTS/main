"""Experimental live state-aware selection through the existing WatAI executor."""
from __future__ import annotations

import time
from pathlib import Path


def generate_state_policy(runtime, predictor, *, text, threshold=.95, executor=None, **kwargs):
    from adaptive_nfe.scheduler import Scheduler
    from adaptive_nfe.executor import Executor
    from adaptive_nfe.fixed_nfe import _RecordingExecutor
    from training.state_capture import StateObserver

    model = runtime.model
    if getattr(model, '_optimize_enabled', False):
        raise ValueError('State-aware research rollouts require eager generation')
    revisions={value.rpartition('@')[2] for value in predictor.metadata['training_checkpoint_ids']}
    if Path(runtime.pretrained_path).name not in revisions or runtime.precision not in predictor.metadata['training_precisions']:
        raise ValueError('Live teacher checkpoint/precision differs from captured training states')

    class StateScheduler(Scheduler):
        def __init__(self):
            super().__init__()
            self.capture = StateObserver()
            self.decisions = []

        def choose_nfe(self, info):
            self.capture(info)
            record = self.capture.records[-1]
            started = time.perf_counter_ns()
            decision = predictor.recommend(text, info.patch_index, record['state_features'],
                                           hidden=self.capture.vectors[-1], experimental=True, threshold=threshold)
            self.decisions.append({**decision, 'patch_index':info.patch_index,
                                   'llm_hidden_hash':record['llm_hidden_hash'],
                                   'capture_elapsed_ms':record['capture_elapsed_ms'],
                                   'prediction_elapsed_ms':(time.perf_counter_ns()-started)/1e6})
            return decision['nfe']

    scheduler=StateScheduler()
    recording=_RecordingExecutor(executor if executor is not None else Executor(model))
    saved=(model.nfe_scheduler,model.dit_executor)
    model.nfe_scheduler,model.dit_executor=scheduler,recording
    try:
        output=runtime.generate(text=text,num_steps=32,**kwargs)
    finally:
        model.nfe_scheduler,model.dit_executor=saved
    schedule=[r['nfe'] for r in scheduler.history]
    if not schedule or recording.calls!=schedule:
        raise RuntimeError('Selected and actually executed NFE schedules differ')
    return {'output':output,'nfe_per_patch':schedule,'decisions':scheduler.decisions,
            'captured_states':scheduler.capture.records}
