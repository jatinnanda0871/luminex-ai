"""
handlers/__init__.py — Handler registry and factory.

Auto-classification routes to: portrait, group, general
Screenshot handler is available but only via --handler screenshot flag.
"""
from __future__ import annotations
from handlers.base       import HandlerConfig
from handlers.portrait   import PortraitHandler
from handlers.group      import GroupHandler
from handlers.screenshot import ScreenshotHandler
from handlers.general    import GeneralHandler
from utils.classifier    import ImageType

_REGISTRY = {
    "portrait":   PortraitHandler,
    "group":      GroupHandler,
    "screenshot": ScreenshotHandler,
    "general":    GeneralHandler,
}


def get_handler(name: str, cfg: HandlerConfig):
    """Get handler by explicit name."""
    cls = _REGISTRY.get(name)
    if cls is None:
        raise ValueError(f"Unknown handler '{name}'. Choose from: {list(_REGISTRY)}")
    return cls(cfg)


def handler_for_type(img_type: ImageType, cfg: HandlerConfig):
    """
    Auto-select handler from classifier result.
    No user input needed — fully automatic routing.
    Falls back to GeneralHandler for any unrecognised type.
    """
    mapping = {
        ImageType.PORTRAIT: PortraitHandler,
        ImageType.GROUP:    GroupHandler,
        ImageType.GENERAL:  GeneralHandler,
    }
    cls = mapping.get(img_type, GeneralHandler)
    return cls(cfg)


def list_handlers() -> list[str]:
    return list(_REGISTRY.keys())
