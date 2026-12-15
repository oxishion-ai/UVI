"""Shion: local UVI assistant and independent experimental model."""

__version__ = "0.1.0"
__all__ = ["ShionServingClient", "ShionServingError", "__version__"]


def __getattr__(name):
    # Old experimental API stays available in the full desktop checkout.
    # The mobile build only packages the stdlib assistant.
    if name in {"ShionServingClient", "ShionServingError"}:
        from . import serving
        return getattr(serving, name)
    raise AttributeError(name)
