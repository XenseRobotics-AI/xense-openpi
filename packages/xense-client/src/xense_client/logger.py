import logging

try:
    from lerobot.utils.robot_utils import get_logger
except ImportError:
    # Offline inference hosts may lack the hardware fork's logging helper.
    get_logger = logging.getLogger

__all__ = ["get_logger"]
