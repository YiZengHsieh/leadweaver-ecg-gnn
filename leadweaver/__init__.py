"""LeadWeaver: missing-lead-tolerant graph neural fusion across ECG leads."""
from .graph import LEADS, physiological_prior  # noqa: F401
from .models import build_model  # noqa: F401

__version__ = "0.1.0"
