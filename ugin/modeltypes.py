"""Closed model-family dispatch. Configurations select data-only architectures.

Configuration parsing is torch-free (see modelconfig); torch is imported only
when a model is actually built.
"""

from .modelconfig import GraphConfig, ModelConfig, configuration  # noqa: F401


def build_model(config):
    config.validate()
    if isinstance(config, GraphConfig):
        from .graphmodel import GraphModel

        return GraphModel(config.spec)
    if not isinstance(config, ModelConfig):
        raise ValueError("Unknown model family")
    from .modelcore import Model

    return Model(config)
