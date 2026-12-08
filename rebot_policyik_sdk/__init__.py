"""User-facing PolicyIK control for the reBot B601-RS and B601-DM."""

__version__ = "0.6.0"

__all__ = ["PolicyIK", "MotionRejected", "HomeHoldingError", "PositionHoldingError", "ControlFault"]


def __getattr__(name):
    # Training imports servo_io without loading the hardware SDK.
    if name in __all__:
        from . import controller
        return getattr(controller, name)
    raise AttributeError(name)
