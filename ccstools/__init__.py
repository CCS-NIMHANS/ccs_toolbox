"""CCS EEG analysis utilities.

The package exposes commonly used feature extraction, signal processing,
file I/O, and plotting helpers while keeping specialised modules available
under ``ccstools.<module>``.
"""

# CCS EEG Toolbox (ccstools)
# (c) 2024 Arun Sasidharan

try:
    from . import eegfeatures
    from .eegfeatures import compute_psd, compute_fooof, compute_irasa, compute_nonlinear, compute_acw
except ImportError:
    pass

try:
    from . import sigproc
    from .sigproc import bootstrapERP, pca, smooth, detecterppeak
except ImportError:
    pass

try:
    from . import fileio
except ImportError:
    pass

try:
    from . import plot
except ImportError:
    pass

__version__ = "0.1.0"
