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

try:
    from . import dfa_fei
    from .dfa_fei import (
        compute_dfa_fei,
        compute_band_biomarkers,
        compute_spectrum_biomarkers,
    )
except ImportError:
    pass

try:
    from . import connectivity
    from .connectivity import (
        compute_connectivitygraphtheory,
        compute_mnebivariateconnectivity,
        compute_fritesbivariateconnectivity,
        compute_frites_gc_connectivity,
        compute_cccbivariateconnectivity,
        merge_channel_features,
    )
except ImportError:
    pass

__version__ = "0.1.0"
