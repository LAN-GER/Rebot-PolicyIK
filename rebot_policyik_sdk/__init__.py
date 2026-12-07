"""User-facing PolicyIK control for the Seeed reBot B601-RS."""

__all__ = ["PolicyIK", "MotionRejected", "HomeHoldingError", "ControlFault"]


def __getattr__(name):
    # Training imports servo_io without loading the hardware SDK.
    if name in __all__:
        from . import controller
        return getattr(controller, name)
    raise AttributeError(name)
