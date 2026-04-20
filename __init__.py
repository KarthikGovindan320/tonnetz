"""Piano Chord Estimator — package init.

Exports are resolved lazily so that importing a single submodule (for example in
tests) does not pull in the heavy separation and transcription dependencies.
"""

__all__ = ['PianoChordEstimator', 'PipelineConfig']


def __getattr__(name):
    if name == 'PianoChordEstimator':
        from pipeline import PianoChordEstimator
        return PianoChordEstimator
    if name == 'PipelineConfig':
        from configs.config import PipelineConfig
        return PipelineConfig
    raise AttributeError(name)
