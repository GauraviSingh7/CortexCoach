"""Configuration package.

Re-exports the settings singleton so callers can write::

    from backend.config import settings
"""

from backend.config.settings import PROJECT_ROOT, Settings, get_settings, settings

__all__ = ["PROJECT_ROOT", "Settings", "get_settings", "settings"]
