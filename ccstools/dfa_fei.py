# -*- coding: utf-8 -*-
"""
dfa_fei.py — Detrended Fluctuation Analysis (DFA) and fE/I (functional
Excitation/Inhibition ratio) for band-limited neuronal amplitude envelopes.

This module is a faithful, from-scratch re-implementation (pure NumPy/SciPy,
no compiled extensions) of the algorithms described in:

  Hardstone, R. et al. (2012). Detrended fluctuation analysis: a scalable
  and versatile tool for studying many aspects of brain function.
  Frontiers in Physiology, 3, 450.

  Bruining, H.*, Hardstone, R.*, Juarez-Martinez, E.L.* et al. (2020).
  Measurement of excitation-inhibition ratio in autism spectrum disorder
  using critical brain dynamics. Scientific Reports, 10, 9195.
  (*joint first author)

The reference implementation these functions were ported from is the
`crosci` package: https://github.com/Critical-Brain-Dynamics/crosci
(Hardstone, Avramiea, Diachenko, Cebi et al.), which is released under the
crosci Academic Public License. The algorithms themselves (DFA: Peng et al.
1994; fE/I: Bruining/Hardstone et al. 2020, Scientific Reports) are public
methodology, but note that commercial use of the fE/I metric is stated by
the original authors to be covered by patent claim PCT/NL2019/050167
("method of determining brain activity"), priority date 16 March 2018.
This re-implementation is provided for academic/research use in ccstools;
anyone considering commercial use of fE/I should independently check the
patent status and the crosci license terms.

Key methodological choices carried over from crosci (and NOT present in
ccstools' existing `dfa`/`mfdfa` features — see module docstring notes
below for the comparison):
  * DFA/fE/I operate on the Hilbert *amplitude* envelope (not power) of a
    narrow-band-filtered signal — this is what makes the exponent relate to
    "criticality" of the oscillation rather than the raw broadband signal.
  * The signal is band-pass filtered with a zero-phase FIR filter (as in
    MNE), and 1 second is trimmed from each end of the filtered signal
    before taking the envelope, to remove filter edge artifacts.
  * The DFA fit interval (the window range, in seconds, over which the
    log-log slope is actually fit) is frequency-band dependent, following
    the empirically-tuned lookup table in `get_dfa_fitting_interval` — this
    avoids contaminating the exponent estimate with oscillatory-period or
    edge-of-recording artifacts.
  * Windows overlap by 50% by default (crosci convention), rather than the
    non-overlapping windows used by ccstools' existing `_dfa`/`_mfdfa`.
"""

import numpy as np
import pandas as pd
from scipy.stats import t as _student_t

try:
    import mne
    _HAS_MNE = True
except ImportError:  # pragma: no cover
    _HAS_MNE = False

from scipy.signal import hilbert


# %% Generalized ESD outlier test
# Ported from PyAstronomy.pyasl.generalizedESD (MIT licensed,
# https://opensource.org/license/mit), which crosci itself vendors under
# ccstools/dfa_fei.py's `outliers.py` equivalent. Kept self-contained here
# so this module has no dependency on either package.
def generalized_esd(x, max_outliers, alpha=0.05, full_output=False, unbiased_var=False):
    """Generalized Extreme Studentized Deviate (ESD) test for outliers.

    Parameters
    ----------
    x : array_like
        Univariate, approximately-normal data.
    max_outliers : int
        Maximum number of outliers to test for (>= 1).
    alpha : float
        Significance level (default 0.05).
    full_output : bool
        If True, also return the R and lambda statistics.
    unbiased_var : bool
        If True, use ddof=1 (unbiased) variance, matching the R/NIST
        implementation. Default False (maximum-likelihood variance).

    Returns
    -------
    n_outliers : int
    outlier_indexes : list[int]
    (R, L, all_candidate_indexes) : only if full_output is True
    """
    if max_outliers < 1:
        raise ValueError("max_outliers must be >= 1")

    xm = np.ma.array(x, dtype=float)
    n = len(xm)
    R, L, candidate_idx = [], [], []

    for i in range(max_outliers + 1):
        xmean = xm.mean()
        xstd = xm.std(ddof=int(unbiased_var))
        rr = np.abs((xm - xmean) / xstd)
        idx = int(np.argmax(rr))
        candidate_idx.append(idx)
        R.append(rr[idx])
        if i >= 1:
            p = 1.0 - alpha / (2.0 * (n - i + 1))
            perc_point = _student_t.ppf(p, n - i - 1)
            L.append(
                (n - i) * perc_point
                / np.sqrt((n - i - 1 + perc_point ** 2) * (n - i + 1))
            )
        xm[idx] = np.ma.masked

    R.pop(-1)

    n_found = 0
    for i in range(max_outliers - 1, -1, -1):
        if R[i] > L[i]:
            n_found = i + 1
            break

    outlier_indexes = candidate_idx[:n_found]
    if full_output:
        return n_found, outlier_indexes, R, L, candidate_idx
    return n_found, outlier_indexes


# %% Windowing helper
def _create_window_indices(length_signal, length_window, window_offset):
    """Index matrix for (possibly overlapping) fixed-length windows."""
    length_window = int(length_window)
    window_offset = int(window_offset)
    window_starts = np.arange(0, length_signal - length_window, window_offset)
    one_window_index = np.arange(length_window)
    all_window_index = (
        window_starts[:, None].astype(int) + one_window_index[None, :]
    )
    return all_window_index


# %% DFA
def dfa(signal, srate, fit_interval, compute_interval, overlap=True, bad_idxes=(),
        min_fit_points=4):
    """Detrended Fluctuation Analysis of (amplitude-envelope) signals.

    Parameters
    ----------
    signal : array, shape (n_channels, n_times)
        Typically the Hilbert amplitude envelope of a narrow-band-filtered
        signal (see `compute_band_biomarkers`), but any 1/f-type signal can
        be passed directly.
    srate : float
        Sampling rate in Hz.
    fit_interval : (float, float)
        Seconds. The window-size range over which the log-log slope
        (the DFA exponent) is fit. Must be contained in `compute_interval`.
    compute_interval : (float, float)
        Seconds, in [0.1, 1000]. The window-size range for which the
        fluctuation function is evaluated (a superset of `fit_interval`,
        kept for diagnostic plotting of the full fluctuation curve).
    overlap : bool
        If True (default), windows overlap by 50%.
    bad_idxes : iterable of int
        Channel indices to skip (returned as NaN).
    min_fit_points : int
        Minimum number of distinct (log-spaced) window sizes required
        inside `fit_interval` to trust the log-log slope. Below this, the
        exponent is a near-meaningless 1-3 point fit (common when a short
        signal forces a narrow fit_interval -- see `compute_band_biomarkers`,
        which is what actually clamps fit_interval/compute_interval to what
        a given signal length can support), so DFA is returned as NaN
        rather than a fitted-but-unreliable number. Does not raise: a
        signal too short for the requested `compute_interval` is a normal,
        expected outcome at the short end of a flexible window range, not
        an error.

    Returns
    -------
    dfa_array : array, shape (n_channels,)
        DFA (Hurst-like) exponent per channel. NaN wherever the fit
        wasn't possible (too few window sizes) or the channel was skipped.
    window_sizes : array, shape (n_windows,)
        Window sizes (in samples) used for the fluctuation function.
    fluctuations : array, shape (n_channels, n_windows)
        Fluctuation function value at each window size, per channel.
    dfa_intercept : array, shape (n_channels,)
        Intercept of the log-log fit (useful for QC / plotting).
    """
    signal = np.asarray(signal, dtype=float)
    num_chans, num_timepoints = signal.shape
    length_signal = num_timepoints

    assert fit_interval[0] >= compute_interval[0] and fit_interval[1] <= compute_interval[1], \
        "fit_interval must be contained in compute_interval"
    assert 0.1 <= compute_interval[0] and compute_interval[1] <= 1000, \
        "compute_interval must be within [0.1, 1000] seconds"

    # Log-spaced window sizes from 0.1s to 1000s (crosci convention),
    # restricted to the requested compute_interval.
    window_sizes = np.floor(np.logspace(-1, 3, 81) * srate).astype(int)
    window_sizes = np.sort(np.unique(window_sizes))
    window_sizes = window_sizes[
        (window_sizes >= compute_interval[0] * srate)
        & (window_sizes <= compute_interval[1] * srate)
    ]

    dfa_array = np.full(num_chans, np.nan)
    dfa_intercept = np.full(num_chans, np.nan)
    fluctuations = np.full((num_chans, len(window_sizes)), np.nan)

    # Graceful (not an exception): compute_interval's top window doesn't fit
    # inside the signal we were actually given -- e.g. a 30s compute_interval
    # on a 2s epoch. This is expected at the short end of a flexible window
    # range (compute_band_biomarkers is responsible for clamping
    # compute_interval sanely before calling here; a caller bypassing that
    # and asking for more than the signal can support just gets NaN back).
    if len(window_sizes) == 0 or max(window_sizes) > num_timepoints:
        return dfa_array, window_sizes, fluctuations, dfa_intercept

    # Position of first/last window inside the fit interval -- same for
    # every channel, so computed once rather than inside the channel loop.
    first = np.argwhere(window_sizes >= fit_interval[0] * srate)[0][0]
    last = np.argwhere(window_sizes <= fit_interval[1] * srate)[-1][0]

    # Nudge the lower edge outward by one window if that window is
    # within 1% of the requested lower bound and closer to it than the
    # first in-range window (matches crosci's edge-snapping behaviour).
    if first > 0:
        lower_candidate = window_sizes[first - 1] / srate
        if abs(lower_candidate - fit_interval[0]) <= fit_interval[0] / 100:
            current = window_sizes[first] / srate
            if abs(lower_candidate - fit_interval[0]) < abs(current - fit_interval[0]):
                first -= 1

    if (last - first + 1) < min_fit_points:
        # Too few scales in the fit range for a trustworthy slope (e.g. a
        # short epoch only leaves 1-3 usable window sizes for this band).
        # Fluctuations are still computed below for QC/plotting, but the
        # exponent itself is left as NaN rather than fit to noise.
        fit_ok = False
    else:
        fit_ok = True

    bad = set(int(b) for b in bad_idxes)

    for ch in range(num_chans):
        if ch in bad:
            continue

        x = signal[ch, :]
        demeaned = x - np.mean(x)
        profile = np.cumsum(demeaned)

        for wi, window_size in enumerate(window_sizes):
            window_overlap = 0.5 if overlap else 0.0
            window_offset = int(np.floor(window_size * (1 - window_overlap)))
            win_idx = _create_window_indices(length_signal, window_size, window_offset)

            x_signal = profile[win_idx]
            # local linear trend per window -> residual sum of squares
            _, fluc, *_ = np.polyfit(
                np.arange(window_size), x_signal.T, deg=1, full=True
            )
            if fluc.size == 0:
                # degenerate (single window / perfectly linear) case
                trend = np.polyval(
                    np.polyfit(np.arange(window_size), x_signal.T, deg=1), np.arange(window_size)
                )
                fluc = np.sum((x_signal - trend.T) ** 2, axis=1)
            det_fluc = np.mean(np.sqrt(fluc / window_size))
            fluctuations[ch, wi] = det_fluc

        if not fit_ok:
            continue

        x = np.log10(window_sizes[first:last + 1])
        y = np.log10(fluctuations[ch, first:last + 1])
        slope, intercept = np.polyfit(x, y, 1)
        dfa_array[ch] = slope
        dfa_intercept[ch] = intercept

    return dfa_array, window_sizes, fluctuations, dfa_intercept


# %% fE/I
def fei(signal, srate, window_size_sec, window_overlap, dfa_array, bad_idxes=(),
        dfa_threshold=0.6, min_windows=4):
    """Functional Excitation/Inhibition ratio (Bruining/Hardstone et al. 2020).

    Parameters
    ----------
    signal : array, shape (n_channels, n_times)
        Amplitude envelope (same signal DFA was computed on).
    srate : float
        Sampling rate in Hz.
    window_size_sec : float
        fE/I window length in seconds (crosci default: 5s).
    window_overlap : float
        Fraction of overlap between windows, 0-1 (crosci default: 0.8).
    dfa_array : array, shape (n_channels,)
        DFA exponent per channel, as returned by `dfa()`. Channels with
        DFA <= dfa_threshold are considered to lack long-range temporal
        correlations and are set to NaN (LRTC is a precondition for fE/I
        to be a meaningful estimate of E/I balance).
    bad_idxes : iterable of int
        Channel indices to skip.
    dfa_threshold : float
        See `dfa_array` above. Default 0.6, per the original methodology.
    min_windows : int
        Minimum number of window placements required to trust the
        amplitude/fluctuation correlation (fE/I needs a reasonable sample
        of windows for both the correlation itself and generalized-ESD
        outlier removal to be meaningful). Below this -- e.g.
        `window_size_sec` left too little signal after clamping to a short
        epoch -- fE/I is returned as NaN rather than computed from a
        handful of points. Graceful, not an error: short epochs legitimately
        can't support fE/I's window scheme.

    Returns
    -------
    fei_outliers_removed : array, shape (n_channels,)
    fei_raw : array, shape (n_channels,)
        Same, but without generalized-ESD outlier removal.
    n_outliers : array, shape (n_channels,)
    windowed_amplitude : array, shape (n_channels, n_windows)
    windowed_fluctuation : array, shape (n_channels, n_windows)
    """
    signal = np.asarray(signal, dtype=float)
    num_chans, length_signal = signal.shape
    window_size = int(window_size_sec * srate)
    window_offset = int(np.floor(window_size * (1 - window_overlap)))

    fei_raw = np.full(num_chans, np.nan)
    fei_outliers_removed = np.full(num_chans, np.nan)
    n_outliers = np.full(num_chans, np.nan)

    if window_size <= 0 or window_offset <= 0 or window_size >= length_signal:
        # Can't place even one full window inside this signal.
        return fei_raw, fei_outliers_removed, n_outliers, \
            np.full((num_chans, 0), np.nan), np.full((num_chans, 0), np.nan)

    all_window_index = _create_window_indices(length_signal, window_size, window_offset)
    num_windows = all_window_index.shape[0]

    w_amp = np.full((num_chans, num_windows), np.nan)
    w_dnf = np.full((num_chans, num_windows), np.nan)

    if num_windows < min_windows:
        # Too few window placements for a trustworthy correlation / outlier
        # test (common once window_size_sec has to be clamped down for a
        # short epoch) -- leave fE/I as NaN rather than compute it from
        # too few points.
        return fei_raw, fei_outliers_removed, n_outliers, w_amp, w_dnf

    bad = set(int(b) for b in bad_idxes)

    for ch in range(num_chans):
        if ch in bad:
            continue

        original_amp = signal[ch, :]
        if np.min(original_amp) == np.max(original_amp):
            continue

        profile = np.cumsum(original_amp - np.mean(original_amp))
        w_original_amp = np.mean(original_amp[all_window_index], axis=1)

        x_amp = np.tile(w_original_amp[:, None], (1, window_size))
        x_signal = profile[all_window_index] / x_amp
        _, fluc, *_ = np.polyfit(np.arange(window_size), x_signal.T, deg=1, full=True)
        w_dnf_ch = np.sqrt(fluc / window_size)

        fei_raw[ch] = 1 - np.corrcoef(w_original_amp, w_dnf_ch)[0, 1]

        gesd_alpha = 0.05
        max_outlier_pct = 0.025  # per dimension; 2 dims -> 5% combined cap
        max_n_outliers = max(int(round(max_outlier_pct * len(w_original_amp))), 2)
        _, out_amp = generalized_esd(w_original_amp, max_n_outliers, gesd_alpha)
        _, out_dnf = generalized_esd(w_dnf_ch, max_n_outliers, gesd_alpha)
        outlier_union = set(out_amp) | set(out_dnf)
        n_outliers[ch] = len(outlier_union)
        keep = np.setdiff1d(np.arange(len(w_original_amp)), np.array(sorted(outlier_union), dtype=int))

        fei_outliers_removed[ch] = 1 - np.corrcoef(
            w_original_amp[keep], w_dnf_ch[keep]
        )[0, 1]

        w_amp[ch, :] = w_original_amp
        w_dnf[ch, :] = w_dnf_ch

    dfa_array = np.asarray(dfa_array, dtype=float)
    below_threshold = dfa_array <= dfa_threshold
    fei_raw[below_threshold] = np.nan
    fei_outliers_removed[below_threshold] = np.nan

    return fei_outliers_removed, fei_raw, n_outliers, w_amp, w_dnf


# %% Frequency-bin / fit-interval helpers
def get_frequency_bins(frequency_range):
    """Log-spaced frequency bins between 1 and 150 Hz (crosci convention)."""
    assert frequency_range[0] >= 1.0 and frequency_range[1] <= 150.0, \
        "frequency_range must be within [1, 150] Hz"

    frequency_bin_delta = [1.0, 4.0]
    frequency_range_full = [frequency_bin_delta[1], 150]
    n_bins_full = 16

    frequencies_full = np.logspace(
        np.log10(frequency_range_full[0]), np.log10(frequency_range_full[-1]), n_bins_full
    )
    frequencies = np.append(frequency_bin_delta[0], frequencies_full)
    myfrequencies = frequencies[
        (np.round(frequencies, 4) >= frequency_range[0])
        & (np.round(frequencies, 4) <= frequency_range[1])
    ]
    return [[myfrequencies[i], myfrequencies[i + 1]] for i in range(len(myfrequencies) - 1)]


def get_dfa_fitting_interval(frequency_interval, max_fit_sec=30.0):
    """Frequency-dependent DFA fit interval, in seconds (Hardstone et al. 2012).

    Parameters
    ----------
    frequency_interval : (float, float)
    max_fit_sec : float
        Upper end of the fit interval. The literature/crosci default is a
        fixed 30s for every band. `compute_band_biomarkers` lowers this at
        call time (not here -- this function always returns the literature
        values) to whatever a given window/epoch length can actually
        support, so a short window still gets the best fit interval
        available rather than failing outright.
    """
    default_lower_fits = [
        5.0, 5.0, 5.0, 3.981, 3.162, 2.238, 1.412, 1.122,
        0.794, 0.562, 0.398, 0.281, 0.141, 0.1, 0.1, 0.1,
    ]
    frequency_bins = get_frequency_bins([1, 150])
    idx_freq = np.where(np.array(frequency_bins)[:, 0] <= frequency_interval[0])[0][-1]
    return [default_lower_fits[idx_freq], max_fit_sec]


def _max_feasible_window_sec(usable_sec, overlap_frac, min_windows=2):
    """Largest window (seconds) that still places >= min_windows windows
    of that size (at the given overlap fraction) inside `usable_sec` of
    signal. Returns 0 if even a single window of any size can't be fit
    `min_windows` times (caller should treat that as "not computable")."""
    if usable_sec <= 0 or min_windows < 1:
        return 0.0
    if min_windows == 1:
        return usable_sec
    step_frac = 1.0 - overlap_frac
    if step_frac <= 0:
        step_frac = 1e-6
    # usable_sec >= window*(1 + step_frac*(min_windows - 1))
    denom = 1.0 + step_frac * (min_windows - 1)
    return usable_sec / denom


# Process-lifetime dedup so a batch job (many epochs x channels x bands)
# prints each distinct "this band/window-length combination isn't
# computable" reason once, not once per epoch.
_WARNED_WINDOW_TOO_SHORT = set()


def _warn_once(key, message):
    if key in _WARNED_WINDOW_TOO_SHORT:
        return
    _WARNED_WINDOW_TOO_SHORT.add(key)
    import warnings
    warnings.warn(message, stacklevel=3)


# %% Band-limited amplitude envelope + biomarker computation
def _band_amplitude_envelope(signal_matrix, srate, frequency_range, edge_trim_sec=1.0):
    """Zero-phase FIR band-pass filter (MNE) + Hilbert amplitude envelope.

    Trims `edge_trim_sec` seconds from each end after filtering to remove
    FIR edge artifacts, matching crosci's `compute_band_biomarkers`.
    """
    if not _HAS_MNE:
        raise ImportError("mne is required for band filtering (pip install mne)")

    filtered = mne.filter.filter_data(
        data=signal_matrix, sfreq=srate,
        l_freq=frequency_range[0], h_freq=frequency_range[1],
        filter_length="auto", l_trans_bandwidth="auto", h_trans_bandwidth="auto",
        fir_window="hamming", phase="zero", fir_design="firwin",
        pad="reflect_limited", verbose=False,
    )
    trim = int(edge_trim_sec * srate)
    if trim > 0 and filtered.shape[1] > 2 * trim:
        filtered = filtered[:, trim: filtered.shape[1] - trim]

    n_fft = int(2 ** np.ceil(np.log2(filtered.shape[1])))
    amp_env = np.abs(hilbert(filtered, N=n_fft, axis=-1))[:, : filtered.shape[1]]
    return amp_env


def compute_band_biomarkers(signal_matrix, srate, frequency_range, overlap=True,
                             bad_idxes=(), fei_window_sec=5, fei_overlap=0.8,
                             compute_fei=True, fit_interval=None,
                             min_fit_points=4, min_fei_windows=4, warn=True):
    """DFA (+ fE/I) for a single frequency band, on a window of ANY length.

    Designed to work on windows/epochs anywhere from ~2s to the crosci
    literature default of needing up to 30s+ of signal: the DFA
    fit_interval, the edge trim, and the fE/I window are all clamped down
    to what `signal_matrix` can actually support before anything is
    computed, instead of asserting/crashing on short input. Where a band's
    literature-standard fit window genuinely cannot fit (e.g. Delta needs
    >=5s per the lower-bound table below, so a 2s window cannot support
    Delta DFA at all), DFA/fE/I for that band come back as NaN -- a
    correct, expected result for that window length, not a bug.

    Parameters
    ----------
    signal_matrix : array, shape (n_channels, n_times)
        Broadband signal (will be band-pass filtered internally). Its
        length (n_times / srate) is the "window size" this function
        adapts to.
    srate : float
        Sampling rate, Hz.
    frequency_range : (float, float)
        Band edges in Hz, within [1, 150].
    overlap : bool
        50% overlapping DFA windows if True (default).
    fei_window_sec, fei_overlap : float
        fE/I window parameters (crosci defaults: 5s, 0.8). Clamped down
        (window shortened, never lengthened) if `signal_matrix` is too
        short to place `min_fei_windows` windows of this size.
    compute_fei : bool
        If False, only DFA is computed (fE/I requires DFA internally
        regardless, since it is used to threshold/NaN out non-scale-free
        channels).
    fit_interval : (float, float) or None
        DFA fit interval in seconds. If None (default), uses the
        frequency-dependent interval from `get_dfa_fitting_interval`,
        then clamped to what `signal_matrix`'s length can support.
    min_fit_points, min_fei_windows : int
        See `dfa`/`fei`. Passed through.
    warn : bool
        If True (default), emit one (process-lifetime deduplicated)
        `warnings.warn` the first time a given band becomes entirely
        uncomputable at a given window length, so a large batch run
        doesn't go silently NaN without a trace, but also doesn't spam
        one warning per epoch/channel.

    Returns
    -------
    dict with keys 'DFA' (n_channels,), and if compute_fei, 'fEI' (n_channels,).
    All-NaN for a band/window-length combination that genuinely can't
    support the literature fit interval (see above) -- check
    `np.isnan(...).all()` if you need to distinguish "ran, NaN result" from
    not having called this at all.
    """
    signal_matrix = np.asarray(signal_matrix, dtype=float)
    n_chan, n_times = signal_matrix.shape
    available_sec = n_times / srate
    nan_out = {"DFA": np.full(n_chan, np.nan)}
    if compute_fei:
        nan_out["fEI"] = np.full(n_chan, np.nan)

    # Edge trim must leave a positive amount of usable signal; a fixed 1s/
    # side (crosci's convention for the long-epoch case) would itself wipe
    # out a 2s window. Scale it down (never up) for short windows, floored
    # at a small, non-zero value so very short windows still get *some*
    # edge protection from filter transients.
    edge_trim_sec = min(1.0, max(0.05, 0.1 * available_sec))
    usable_sec = available_sec - 2 * edge_trim_sec
    if usable_sec <= 0:
        if warn:
            _warn_once(
                ("too_short", round(available_sec, 3)),
                f"dfa_fei: window of {available_sec:.2f}s is too short to "
                f"leave any usable signal after edge trimming -- returning "
                f"NaN for all bands. Need at least ~{2 * 0.05 + 0.2:.2f}s.",
            )
        return nan_out

    if fit_interval is None:
        fit_interval = get_dfa_fitting_interval(frequency_range)
    lower_fit = fit_interval[0]

    # Clamp the fit interval's upper bound to what usable_sec can support:
    # need >= min_fit_points distinct window placements at the top of the
    # range, spaced per `overlap`.
    max_upper = _max_feasible_window_sec(
        usable_sec, 0.5 if overlap else 0.0, min_windows=2)
    upper_fit = min(fit_interval[1], max_upper)

    band_name = f"{frequency_range[0]:g}-{frequency_range[1]:g}Hz"
    if upper_fit < lower_fit:
        # This band's literature-minimum fit window doesn't fit even once
        # in the usable signal at this window length -- not computable,
        # full stop (not specific to this epoch; same for every epoch of
        # this length).
        if warn:
            _warn_once(
                ("band_infeasible", band_name, round(available_sec, 2)),
                f"dfa_fei: {band_name} DFA/fE:I needs >={lower_fit:g}s per "
                f"the standard fit interval, but only {usable_sec:.2f}s is "
                f"usable from a {available_sec:.2f}s window -- returning "
                f"NaN for this band at this window length.",
            )
        return nan_out

    compute_interval = [lower_fit, upper_fit]
    fit_interval = compute_interval

    amp_env = _band_amplitude_envelope(
        signal_matrix, srate, frequency_range, edge_trim_sec=edge_trim_sec)

    dfa_array, _, _, _ = dfa(
        amp_env, srate, fit_interval, compute_interval, overlap, bad_idxes,
        min_fit_points=min_fit_points,
    )

    out = {"DFA": dfa_array}
    if compute_fei:
        # fE/I's own window must also fit inside the (already edge-trimmed)
        # amplitude envelope -- shorten it if necessary, same logic as above
        # but for fei()'s min_windows requirement instead of DFA's min_fit_points.
        amp_env_sec = amp_env.shape[-1] / srate
        max_fei_window = _max_feasible_window_sec(
            amp_env_sec, fei_overlap, min_windows=min_fei_windows)
        eff_fei_window_sec = min(fei_window_sec, max_fei_window)
        if eff_fei_window_sec < 0.1:
            if warn:
                _warn_once(
                    ("fei_infeasible", band_name, round(available_sec, 2)),
                    f"dfa_fei: {band_name} fE:I needs enough signal for "
                    f"{min_fei_windows} windows, but only {amp_env_sec:.2f}s "
                    f"is available after filtering/trimming a "
                    f"{available_sec:.2f}s window -- returning NaN fE:I for "
                    f"this band at this window length (DFA above may still "
                    f"be valid).",
                )
            out["fEI"] = np.full(n_chan, np.nan)
        else:
            fei_removed, _, _, _, _ = fei(
                amp_env, srate, eff_fei_window_sec, fei_overlap, dfa_array,
                bad_idxes, min_windows=min_fei_windows,
            )
            out["fEI"] = fei_removed
    return out


def compute_spectrum_biomarkers(signal_matrix, srate, spectrum_frequency_range,
                                 overlap=True, bad_idxes=(), compute_fei=True):
    """DFA (+ fE/I) across all log-spaced frequency bins in a spectrum range."""
    frequency_bins = get_frequency_bins(spectrum_frequency_range)
    num_channels = signal_matrix.shape[0]

    out = {"DFA": np.zeros((num_channels, len(frequency_bins)))}
    if compute_fei:
        out["fEI"] = np.zeros((num_channels, len(frequency_bins)))

    for idx, band in enumerate(frequency_bins):
        band_out = compute_band_biomarkers(
            signal_matrix, srate, band, overlap=overlap, bad_idxes=bad_idxes,
            compute_fei=compute_fei,
        )
        out["DFA"][:, idx] = band_out["DFA"]
        if compute_fei:
            out["fEI"][:, idx] = band_out["fEI"]

    return out, frequency_bins


# %% ccstools-style convenience wrapper (epoch x channel x time -> DataFrame)
def compute_dfa_fei(
        data, srate, chanlist,
        bands=[(1, 4, 'Delta'), (4, 8, 'Theta'), (6, 10, 'ThetaAlpha'), (8, 12, 'Alpha'),
               (12, 18, 'Beta1'), (18, 30, 'Beta2'), (30, 40, 'Gamma1')],
        overlap=True, compute_fei=True, bad_idxes=(),
        fei_window_sec=5, fei_overlap=0.8,
        min_fit_points=4, min_fei_windows=4, warn=True):
    """DFA and fE/I per epoch, channel and band, in the ccstools feature-table style.

    Works on epochs of ANY length from ~2s up to the crosci literature
    default (fit intervals up to 30s, so epochs of 60-90s+ get the full
    literature-standard fit range for the low-frequency bands). Shorter
    epochs are handled gracefully, not by crashing: for each band,
    `compute_band_biomarkers` clamps the DFA fit interval, edge trim, and
    fE/I window to whatever the epoch length can actually support, and
    returns NaN (not an exception) for a band whose literature-minimum fit
    window genuinely doesn't fit (e.g. Delta needs >=5s per side, so a 2s
    epoch will have NaN `Delta_DFA`/`Delta_fEI` but a populated
    `Gamma1_DFA`/`Gamma1_fEI`, whose fit window is already sub-second).

    Parameters
    ----------
    data : array, shape (n_epoch, n_chan, n_times) or (n_chan, n_times)
        EEG data (broadband, e.g. after standard preprocessing). Epoch
        length (n_times / srate) is the "window size" every band adapts
        to -- see above for what that does and doesn't make computable.
    srate : float
        Sampling rate, Hz.
    chanlist : list[str]
        Channel names, length n_chan.
    bands : list[(float, float, str)]
        (low_hz, high_hz, name) tuples. Default matches the band
        convention already used elsewhere in ccstools (eegfeatures.py).
    overlap, compute_fei, bad_idxes, fei_window_sec, fei_overlap,
    min_fit_points, min_fei_windows, warn
        See `compute_band_biomarkers`.

    Returns
    -------
    pandas.DataFrame with one row per (epoch, channel), columns
    '{band}_DFA' and (if compute_fei) '{band}_fEI', plus 'Chan' and
    'Epoch' columns, matching the layout of e.g. `compute_nonlinear`.
    NaN for a given (epoch, band) is a legitimate "not computable at this
    window length" result, not necessarily a failure -- see above.
    """
    data = np.asarray(data, dtype=float)
    if data.ndim == 2:
        data = data[None, ...]
    n_epoch, n_chan, _ = data.shape

    rows = []
    for e in range(n_epoch):
        band_cols = {}
        for lo, hi, name in bands:
            out = compute_band_biomarkers(
                data[e], srate, (lo, hi), overlap=overlap,
                bad_idxes=bad_idxes, compute_fei=compute_fei,
                fei_window_sec=fei_window_sec, fei_overlap=fei_overlap,
                min_fit_points=min_fit_points, min_fei_windows=min_fei_windows,
                warn=warn,
            )
            band_cols[f"{name}_DFA"] = out["DFA"]
            if compute_fei:
                band_cols[f"{name}_fEI"] = out["fEI"]

        df_epoch = pd.DataFrame(band_cols)
        df_epoch["Chan"] = chanlist
        df_epoch["Epoch"] = e + 1
        rows.append(df_epoch)

    return pd.concat(rows, axis=0, ignore_index=True)
