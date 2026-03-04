"""
RCT Revenue Forecasting Package — Validation subset
"""
from pkgutil import extend_path
__path__ = extend_path(__path__, __name__)

__version__ = "0.1.0"

from .config.config_manager import ConfigManager

try:
    from .validation.validator import ValidationManager, ValidationRule
    from .validation.segment_filter import SegmentFilterConfig, filter_segments, generate_excluded_pcs_report
    VALIDATION_AVAILABLE = True
except ImportError:
    ValidationManager = None
    ValidationRule = None
    SegmentFilterConfig = None
    filter_segments = None
    generate_excluded_pcs_report = None
    VALIDATION_AVAILABLE = False

__all__ = ["ConfigManager"]
if VALIDATION_AVAILABLE:
    __all__ += ["ValidationManager", "ValidationRule", "SegmentFilterConfig", "filter_segments", "generate_excluded_pcs_report"]
