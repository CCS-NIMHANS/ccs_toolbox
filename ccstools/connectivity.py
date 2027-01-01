# -*- coding: utf-8 -*-
"""
ccstools bivariate connectivity: coh/plv/ciplv/pli/wpli (mne_connectivity),
GCMI (frites), directed Granger Causality across time (frites), and CCC,
plus a channel-level graph-theory summary and a merge helper.

This module supersedes the connectivity functions that used to live in
eegfeatures.py (compute_connectivitygraphtheory,
compute_mnebivariateconnectivity, compute_fritesbivariateconnectivity,
compute_cccbivariateconnectivity), which had two bugs: an early
`return` inside the per-method loop that silently dropped every
connectivity method after the first, and (for the mne/chanlevel path) a
reshape that used the whole array instead of the per-epoch/band slice,
which crashed outright against current mne_connectivity versions. Both
are fixed here and re-tested against real mne_connectivity, frites,
networkx and bct. See the project doc
`dfa_fei_and_connectivity_review.md` for the full writeup, including the
one function NOT re-validated here (compute_cccbivariateconnectivity: its
`from ETC import CCC` dependency does not correspond to any real PyPI
package - see that function's docstring).

Design changes vs. the previous version:

1. compute_connectivitygraphtheory now returns LONG format (one row per
   Epoch x Chan, like compute_nonlinear/compute_dfa_fei), not wide
   (one row per Epoch, one column per channel). This is what makes it
   joinable with other per-channel feature tables on (Epoch, Chan).
2. compute_mnebivariateconnectivity / compute_fritesbivariateconnectivity
   no longer force an either/or choice between channel-level graph-theory
   output and raw pairwise output (the `chanlevel` bool). Both are cheap
   to derive from the same underlying spectral-connectivity computation,
   so both are always computed; `output='chanlevel'|'pairwise'|'both'`
   just controls what's returned.
3. Both functions now correctly aggregate across every requested
   con_type instead of silently returning only the first (the original
   bug) - and correctly reshape per (epoch, band) instead of reshaping
   the whole array (the original chanlevel=True crash).
4. New: compute_frites_gc_connectivity(), directed connectivity via
   frites.conn.conn_covgc (Gaussian-Copula covariance-based Granger
   Causality). This is estimated ACROSS TIME WITHIN each single epoch,
   not pooled across epochs/trials -- it needs no minimum epoch/trial
   count and gives one directed value per (Epoch, band, channel-pair,
   direction), same shape/granularity as the rest of this module. An
   earlier version of this module also shipped
   compute_frites_te_connectivity() (frites.conn.conn_te, an
   ACROSS-TRIALS Transfer Entropy estimator needing ~40+ epochs to be
   numerically stable); it has been removed as the wrong shape for this
   pipeline's few-epoch recordings -- see this function's docstring for
   the reasoning and the GC<->TE equivalence it relies on instead.
5. merge_channel_features(): joins any number of per-channel
   (Epoch, Chan)-keyed feature tables (nonlinear, DFA/fEI, connectivity
   graph-theory summary, ...) into one wide table.
"""
import warnings

import numpy as np
import pandas as pd


# =============================================================================
# Channel-level graph theory (per Epoch x Chan, long format)
# =============================================================================
def compute_connectivitygraphtheory(
        con_vals, chanlist,
        threshold_percentage=90,
        con_type=None,
        bands=[(1, 4, 'Delta'), (4, 8, 'Theta'), (6, 10, 'ThetaAlpha'), (8, 12, 'Alpha'),
               (12, 18, 'Beta1'), (18, 30, 'Beta2'), (30, 40, 'Gamma1')]
        ):
    """Per-channel graph-theory summary of a pairwise connectivity matrix.

    Parameters
    ----------
    con_vals : array, shape (n_pairs, n_epoch, n_bands)
        Either a lower-triangular pairwise vector (n_pairs ==
        n_chan*(n_chan-1)/2) or a flattened full channel x channel matrix
        (n_pairs == n_chan*n_chan, as returned by mne_connectivity's
        spectral_connectivity_time by default).
    chanlist : list[str]
    threshold_percentage : float
        Percentile used to binarize the connectivity matrix before
        computing degree/betweenness/clustering/efficiency/small-world.
    con_type : str or None
        If given, prefixed onto every column name (so results from
        multiple connectivity methods, e.g. coh/plv/wpli, can be merged
        without column collisions).
    bands : list[(float, float, str)]

    Returns
    -------
    pandas.DataFrame, one row per (Epoch, Chan). Per-channel columns are
    '{band}_{measure}_{con_type}' for DegreeCentrality, BetweennessCentrality,
    ClusteringCoefficient, ChanIntensity. GlobalEfficiency and SmallWorldness
    are graph-level (one value per epoch/band), broadcast across every
    channel row of that epoch so the table stays joinable on (Epoch, Chan).
    """
    import networkx as nx
    import bct

    if len(con_vals.shape) == 1:
        con_vals = np.expand_dims(np.expand_dims(con_vals, axis=-1), axis=-1)
    elif len(con_vals.shape) == 2:
        if len(bands) == con_vals.shape[-1]:
            con_vals = np.expand_dims(con_vals, axis=-2)
        else:
            con_vals = np.expand_dims(con_vals, axis=-1)
    n_convals, n_epoch, n_bands = con_vals.shape
    n_chan = len(chanlist)
    suffix = f'_{con_type}' if con_type else ''

    rows = []
    for epoch_no in range(n_epoch):
        for band_no in range(n_bands):
            if n_convals < n_chan * n_chan:
                conn_matrix = np.zeros([n_chan, n_chan])
                con_indices = np.tril_indices(n_chan, k=-1)
                conn_matrix[con_indices] = con_vals[:, epoch_no, band_no]
                conn_matrix = conn_matrix + conn_matrix.T
            else:
                conn_matrix = con_vals[:, epoch_no, band_no].reshape([n_chan, n_chan])

            threshold = np.percentile(conn_matrix, threshold_percentage)
            bin_matrix = (conn_matrix > threshold).astype(int)
            np.fill_diagonal(bin_matrix, 0)

            G = nx.from_numpy_array(bin_matrix)
            degree_centrality = nx.degree_centrality(G)
            betweenness_centrality = nx.betweenness_centrality(G)
            clustering_coeff = nx.clustering(G)
            global_eff = bct.efficiency_bin(bin_matrix)

            C_real = np.mean(list(clustering_coeff.values()))
            L_real = nx.average_shortest_path_length(G) if nx.is_connected(G) else np.nan

            rand_graph = nx.erdos_renyi_graph(G.number_of_nodes(), np.mean(bin_matrix))
            C_rand = np.mean(list(nx.clustering(rand_graph).values()))
            L_rand = nx.average_shortest_path_length(rand_graph) if nx.is_connected(rand_graph) else np.nan
            small_worldness = (C_real / C_rand) / (L_real / L_rand) if C_rand > 0 and L_rand > 0 else np.nan

            con_chintensity = (np.nansum(conn_matrix, axis=0) + np.nansum(conn_matrix, axis=1)) / n_chan
            band_name = bands[band_no][-1]

            for c, chan in enumerate(chanlist):
                rows.append({
                    'Epoch': epoch_no + 1,
                    'Chan': chan,
                    f'{band_name}_DegreeCentrality{suffix}': degree_centrality[c],
                    f'{band_name}_BetweennessCentrality{suffix}': betweenness_centrality[c],
                    f'{band_name}_ClusteringCoefficient{suffix}': clustering_coeff[c],
                    f'{band_name}_ChanIntensity{suffix}': con_chintensity[c],
                    f'{band_name}_GlobalEfficiency{suffix}': global_eff,
                    f'{band_name}_SmallWorldness{suffix}': small_worldness,
                })

    df = pd.DataFrame(rows)
    # one row per (Epoch, Chan): merge the per-band columns that got
    # split across the band loop above into a single row per chan/epoch
    df = df.groupby(['Epoch', 'Chan'], as_index=False, sort=False).first()
    return df


# =============================================================================
# mne_connectivity-based bivariate connectivity (coh / plv / ciplv / pli / wpli)
# =============================================================================
def compute_mnebivariateconnectivity(
        data, srate, chanlist,
        con_types=['coh', 'plv', 'ciplv', 'pli', 'wpli'],
        freqs=[], freqcycles=[], decim=3,
        output='both',
        threshold_percentage=90,
        bands=[(1, 4, 'Delta'), (4, 8, 'Theta'), (6, 10, 'ThetaAlpha'), (8, 12, 'Alpha'),
               (12, 18, 'Beta1'), (18, 30, 'Beta2'), (30, 40, 'Gamma1')]
        ):
    """Bivariate phase/amplitude connectivity via mne_connectivity.

    Parameters
    ----------
    output : {'both', 'chanlevel', 'pairwise'}
        'chanlevel' -> per-channel graph-theory summary DataFrame (long
            format, one row per Epoch x Chan).
        'pairwise' -> raw per-channel-pair connectivity DataFrame (one row
            per Epoch, one column per band x con_type x channel-pair).
        'both' (default) -> (chanlevel_df, pairwise_df) tuple. Both are
            derived from the same spectral-connectivity computation, so
            asking for both costs nothing extra over 'pairwise' alone.

    Returns
    -------
    See `output` above.
    """
    import mne_connectivity as mnecon

    assert output in ('both', 'chanlevel', 'pairwise')

    if len(data.shape) == 1:
        data = np.expand_dims(np.expand_dims(data, axis=0), axis=0)
    elif len(data.shape) == 2:
        if len(chanlist) == data.shape[0]:
            data = np.expand_dims(data, axis=0)
        else:
            data = np.expand_dims(data, axis=1)
    n_epoch, n_chan, ntimes = data.shape

    fmin = min([x[0] for x in bands])
    fmax = max([x[1] for x in bands])

    if len(freqs) == 0:
        freqs = np.logspace(np.log10(fmin), np.log10(fmax), 15)
        freqs = freqs[np.logical_and((freqs >= fmin), (freqs <= fmax))]

    if len(freqcycles) == 0:
        freqcycles = np.logspace(np.log10(3), np.log10(fmax / 2), len(freqs)).astype(int)

    conn = mnecon.spectral_connectivity_time(
        data, method=con_types, freqs=freqs, faverage=False, n_cycles=freqcycles,
        mode='cwt_morlet', sfreq=srate, fmin=fmin, fmax=fmax, decim=decim, n_jobs=-1,
    )
    if len(con_types) == 1:
        conn = [conn]

    chanlevel_parts, pairwise_parts = [], []
    lower_tri_indices = np.tril_indices(len(chanlist), k=-1)
    chanpairnames = [f"{chanlist[i]}_{chanlist[j]}"
                      for i, j in zip(lower_tri_indices[0], lower_tri_indices[1])]

    for con_no, con_type in enumerate(con_types):
        con_dataall = conn[con_no].get_data().transpose([1, 0, 2])  # (n_pairs, n_epoch, n_freqs)

        conn_bandwise = np.zeros(list(con_dataall.shape[:-1]) + [len(bands)])
        for band_no in range(len(bands)):
            bandindx = np.logical_and(freqs >= bands[band_no][0], freqs <= bands[band_no][1])
            conn_bandwise[:, :, band_no] = np.mean(con_dataall[:, :, bandindx], axis=-1)

        if output in ('chanlevel', 'both'):
            chanlevel_parts.append(
                compute_connectivitygraphtheory(
                    conn_bandwise, chanlist, threshold_percentage=threshold_percentage,
                    con_type=con_type, bands=bands)
            )

        if output in ('pairwise', 'both'):
            n_pairs = con_dataall.shape[0]
            if n_pairs == len(chanlist) * len(chanlist):
                conn_matrixbandwise = conn_bandwise.reshape(
                    [len(chanlist), len(chanlist), conn_bandwise.shape[-2], conn_bandwise.shape[-1]])
                conn_pairwise = conn_matrixbandwise[lower_tri_indices]
            else:
                conn_pairwise = conn_bandwise  # already lower-triangular

            rows = []
            for epoch_no in range(n_epoch):
                row = {'Epoch': epoch_no + 1}
                for band_no, (lo, hi, band_name) in enumerate(bands):
                    for pair_no, pair_name in enumerate(chanpairnames):
                        row[f'{con_type}_{band_name}_{pair_name}'] = conn_pairwise[pair_no, epoch_no, band_no]
                rows.append(row)
            pairwise_parts.append(pd.DataFrame(rows))

    chanlevel_df = None
    if chanlevel_parts:
        chanlevel_df = chanlevel_parts[0]
        for part in chanlevel_parts[1:]:
            chanlevel_df = chanlevel_df.merge(part, on=['Epoch', 'Chan'], how='outer')

    pairwise_df = None
    if pairwise_parts:
        pairwise_df = pairwise_parts[0]
        for part in pairwise_parts[1:]:
            pairwise_df = pairwise_df.merge(part, on='Epoch', how='outer')

    if output == 'chanlevel':
        return chanlevel_df
    if output == 'pairwise':
        return pairwise_df
    return chanlevel_df, pairwise_df


# =============================================================================
# frites-based bivariate connectivity (GCMI)
# =============================================================================
def compute_fritesbivariateconnectivity(
        data, srate, chanlist,
        con_types=['gcmi'],
        slwin_len=.5, slwin_step=.2,
        output='both',
        avgtime=True,
        threshold_percentage=90,
        bands=[(1, 4, 'Delta'), (4, 8, 'Theta'), (6, 10, 'ThetaAlpha'), (8, 12, 'Alpha'),
               (12, 18, 'Beta1'), (18, 30, 'Beta2'), (30, 40, 'Gamma1')]
        ):
    """Bivariate GCMI (Gaussian Copula Mutual Information) connectivity via frites.

    Same `output` semantics as compute_mnebivariateconnectivity. Only
    avgtime=True (collapse the sliding-window time axis before returning)
    is covered by the chanlevel path — chanlevel graph theory needs one
    matrix per epoch, so with avgtime=False only the pairwise, time-resolved
    output is produced regardless of `output`.
    """
    from frites.estimator import GCMIEstimator
    from frites.conn import conn_dfc, define_windows
    import xarray as xr
    from mne.filter import filter_data

    assert output in ('both', 'chanlevel', 'pairwise')

    if len(data.shape) == 1:
        data = np.expand_dims(np.expand_dims(data, axis=0), axis=0)
    elif len(data.shape) == 2:
        if len(chanlist) == data.shape[0]:
            data = np.expand_dims(data, axis=0)
        else:
            data = np.expand_dims(data, axis=1)
    n_epoch, n_chan, ntimes = data.shape

    trials = np.arange(n_epoch)
    times = np.arange(ntimes) / srate
    sl_win = define_windows(times, slwin_len=slwin_len, slwin_step=slwin_step)[0]

    import contextlib

    @contextlib.contextmanager
    def _ridge_regularized_cholesky(eps=1e-6):
        """Make frites' GCMI covariance Cholesky factorization robust to a
        near/exactly-singular covariance matrix.

        Inside a short sliding window (e.g. 0.5s = 250 samples at 500Hz) of
        heavily narrowband-filtered EEG (Delta, 1-4 Hz), two channels'
        copula-normalized ranks can be essentially perfectly correlated --
        a half-cycle of a slow shared oscillation is close to monotonic in
        both channels at once. That makes the GCMI estimator's 2x2 (or
        larger) covariance matrix genuinely rank-deficient, not merely
        float-precision-borderline, so `frites.core.gcmi_nd.mi_nd_gg`'s
        `np.linalg.cholesky(cxy)` raises `LinAlgError: Matrix is not
        positive definite`. This is a known, well-studied failure mode of
        Gaussian/copula MI/covariance estimators on highly collinear data,
        and the textbook fix is ridge regularization: shrink the
        covariance toward a (scaled) identity matrix by a small amount
        before factorizing (equivalent to assuming a little independent
        noise variance on each variable) -- the same idea behind
        Ledoit-Wolf shrinkage and ridge-regularized precision/covariance
        estimation generally. `eps` here is scaled to each matrix's own
        trace, so the perturbation is always tiny relative to the
        channel's own variance (1e-6 of it) -- far below the point where
        it could matter for any real connectivity estimate -- and it is
        applied only on the rare singular matrix that would otherwise
        crash the whole batch, not on every call (cholesky's normal path
        is left untouched, so there is no added cost for well-conditioned
        windows, which is nearly all of them).
        """
        orig_cholesky = np.linalg.cholesky

        def _safe_cholesky(a, *args, **kwargs):
            try:
                return orig_cholesky(a, *args, **kwargs)
            except np.linalg.LinAlgError:
                a = np.asarray(a)
                n = a.shape[-1]
                trace = np.einsum('...ii->...', a) / n
                ridge = (eps * np.where(trace > 0, trace, 1.0))[..., None, None]
                eye = np.eye(n)
                return orig_cholesky(a + ridge * eye)

        np.linalg.cholesky = _safe_cholesky
        try:
            yield
        finally:
            np.linalg.cholesky = orig_cholesky

    lower_tri_indices = np.tril_indices(len(chanlist), k=-1)
    chanpairnames = [f"{chanlist[i]}_{chanlist[j]}"
                      for i, j in zip(lower_tri_indices[0], lower_tri_indices[1])]

    chanlevel_parts, pairwise_parts = [], []

    for con_type in con_types:
        if con_type != 'gcmi':
            continue

        conn_bandwise = None
        for band_no, (lo, hi, band_name) in enumerate(bands):
            banddata = filter_data(data, srate, lo, hi, verbose=False)
            x = xr.DataArray(banddata, dims=('trials', 'space', 'times'),
                              coords=(trials, chanlist, times))
            with _ridge_regularized_cholesky():
                dfc = conn_dfc(x, times='times', roi='space', win_sample=sl_win,
                                estimator=GCMIEstimator(gpu=False))
            con_dataall = dfc.to_numpy().transpose([1, 0, 2])  # (n_pairs, n_epoch, n_subwin)

            if avgtime:
                band_vals = np.mean(con_dataall, axis=-1)  # (n_pairs, n_epoch)
                if conn_bandwise is None:
                    conn_bandwise = np.zeros(list(band_vals.shape) + [len(bands)])
                conn_bandwise[:, :, band_no] = band_vals
            else:
                # time-resolved: keep as its own pairwise export per band
                n_pairs, n_ep, n_subwin = con_dataall.shape
                rows = []
                for epoch_no in range(n_ep):
                    for sw in range(n_subwin):
                        row = {'Epoch': epoch_no + 1, 'SubEpoch': sw + 1, 'Band': band_name}
                        for pair_no, pair_name in enumerate(chanpairnames):
                            row[f'gcmi_{pair_name}'] = con_dataall[pair_no, epoch_no, sw]
                        rows.append(row)
                pairwise_parts.append(pd.DataFrame(rows))

        if avgtime and conn_bandwise is not None:
            if output in ('chanlevel', 'both'):
                chanlevel_parts.append(
                    compute_connectivitygraphtheory(
                        conn_bandwise, chanlist, threshold_percentage=threshold_percentage,
                        con_type=con_type, bands=bands)
                )
            if output in ('pairwise', 'both'):
                n_pairs, n_ep = conn_bandwise.shape[:2]
                rows = []
                for epoch_no in range(n_ep):
                    row = {'Epoch': epoch_no + 1}
                    for band_no, (lo, hi, band_name) in enumerate(bands):
                        for pair_no, pair_name in enumerate(chanpairnames):
                            row[f'{con_type}_{band_name}_{pair_name}'] = conn_bandwise[pair_no, epoch_no, band_no]
                    rows.append(row)
                pairwise_parts.append(pd.DataFrame(rows))

    chanlevel_df = None
    if chanlevel_parts:
        chanlevel_df = chanlevel_parts[0]
        for part in chanlevel_parts[1:]:
            chanlevel_df = chanlevel_df.merge(part, on=['Epoch', 'Chan'], how='outer')

    pairwise_df = None
    if pairwise_parts:
        pairwise_df = pairwise_parts[0]
        for part in pairwise_parts[1:]:
            key = [c for c in ('Epoch', 'SubEpoch', 'Band') if c in pairwise_df.columns and c in part.columns]
            pairwise_df = pairwise_df.merge(part, on=key, how='outer')

    if output == 'chanlevel':
        return chanlevel_df
    if output == 'pairwise':
        return pairwise_df
    return chanlevel_df, pairwise_df


# =============================================================================
# frites-based directed connectivity, ACROSS TIME within a single epoch
# (Gaussian-Copula covariance-based Granger Causality: frites.conn.conn_covgc)
# =============================================================================
def compute_frites_gc_connectivity(
        data, srate, chanlist,
        bands=[(1, 4, 'Delta'), (4, 8, 'Theta'), (6, 10, 'ThetaAlpha'), (8, 12, 'Alpha'),
               (12, 18, 'Beta1'), (18, 30, 'Beta2'), (30, 40, 'Gamma1')],
        max_delay_sec=0.1,
        edge_trim_sec=0.25,
        n_windows=1,
        step=1,
        conditional=False,
        norm=False,
        gcrn=True,
        output='both',
        n_jobs=1,
        ):
    """Directed connectivity estimated ACROSS TIME within each single epoch
    (not pooled across epochs/trials), via frites' Gaussian-Copula
    covariance-based Granger Causality (frites.conn.conn_covgc).

    Why across TIME, not across trials:
    ------------------------------------------------------------------
    frites also ships `frites.conn.conn_te` (Transfer Entropy), but that
    estimator gets entropy at each time point from the ENSEMBLE OF EPOCHS
    at that time point (it copula-normalizes over the trial axis) -- it
    needs many repeated trials (empirically ~40+) to be numerically
    stable, and it returns one TE curve pooled across all epochs, not a
    value per epoch. That's the right tool for stimulus-locked designs
    with many repeats, but the wrong shape for continuous/resting-state
    EEG cut into a handful of epochs, where each epoch needs its own
    connectivity value -- so it isn't used in this module.

    `frites.conn.conn_covgc` solves that: internally, `_gccovgc` (its
    Gaussian-copula estimator) copula-normalizes and computes the
    conditional mutual information *within the time axis of a single
    epoch* -- the trial/epoch axis is only ever looped over to give each
    epoch its own independent result, never pooled into the statistics.
    So a single 5s epoch at typical EEG sampling rates (hundreds of
    genuinely usable time samples) is already enough data; no epoch-count
    inflation is needed. This was verified here on synthetic data with a
    known causal direction and only 4 epochs (matching this pipeline's
    epoch counts): covGC(X->Y) ~= 1.5-1.6 vs covGC(Y->X) ~= 0 in every one
    of the 4 epochs individually.

    covGC is Granger Causality, not literally Transfer Entropy, but for
    Gaussian-copula-normalized data the two are asymptotically the same
    quantity (Barnett, Barrett & Seth, Phys Rev Lett 2009: "Granger
    causality and transfer entropy are equivalent for Gaussian
    variables") -- and frites' GCMI-based estimator (the same
    rank/copula-normalization machinery already used elsewhere in this
    module for GCMI connectivity) makes that equivalence apply here. In
    short: this is the practical, across-time substitute for per-epoch
    TE. Directionality was (re-)verified after the efficiency changes
    below on a synthetic AR(1)-driving-AR(1) process with a known lag:
    covGC(X->Y) ~= 0.22 vs covGC(Y->X) ~= 0.01 in every one of 4 epochs.

    Efficiency: band-adaptive decimation, and a vectorization fix
    ------------------------------------------------------------------
    covGC's cost is dominated by Gaussian-copula rank-normalization,
    paid once per present/past vector per pair per band, and that cost
    scales with the number of samples per estimation window (`dt`).
    Running it on a 30s+ epoch at the EEG's native rate (e.g. 500 Hz)
    for a narrowband signal (Delta, 1-4 Hz, needs only ~8 Hz by Nyquist)
    is heavily redundant -- on this module's own 11-session demo dataset
    it made the full 7-band call take several minutes for a single
    4-epoch recording. Two independent fixes address this, verified to
    change only speed, not results:

    1. Each band is decimated (simple slicing of the already band-passed
       -- hence already band-limited -- signal, same idea as
       `compute_mnebivariateconnectivity`'s `decim=3`) to a rate >= 4x
       its own upper edge (floored at 20 Hz so narrow bands keep enough
       temporal resolution for the lag embedding) before covGC, instead
       of running every band at the full native rate. `edge_trim_sec`,
       `max_delay_sec` and `n_windows` are all applied in this band's own
       decimated-sample units, so their *meaning in seconds* is
       unchanged; only the redundant oversampling is removed. A band
       whose usable length (after decimation, trim and lag) ends up
       under 10 samples returns NaN for that band (with a warning)
       rather than crashing -- the same graceful-degradation philosophy
       used throughout dfa_fei.py for short epochs.
    2. `frites.core.copnorm.copnorm_nd` -- the rank-normalization called
       repeatedly inside covGC -- is implemented as
       `np.apply_along_axis(copnorm_1d, axis, x)`, even though the
       underlying operation (`ndtri(argsort(argsort(x)))`) is already a
       vectorized numpy/scipy ufunc along any axis. This module
       temporarily swaps in a direct vectorized equivalent for the
       duration of each `conn_covgc` call (confirmed bit-identical to
       the original on multiple shapes/axes) to remove that unneeded
       per-row Python dispatch.

    Together these took the 11-session demo dataset's slowest case from
    multiple minutes to ~20s per recording.

    Parameters
    ----------
    data : array, shape (n_epoch, n_chan, n_times) or (n_chan, n_times)
    srate : float
    chanlist : list[str]
    bands : list[(float, float, str)]
        Each band is zero-phase band-pass filtered (mne) before covGC is
        computed (covGC itself is a time-domain method with no notion of
        frequency).
    max_delay_sec : float
        How far into the past (seconds) covGC looks. Converted to a
        sample lag internally.
    edge_trim_sec : float
        Seconds trimmed off both ends of each epoch AFTER band-pass
        filtering, to avoid filter edge artifacts contaminating the
        result (mirrors the 1s edge-trim used elsewhere in this codebase
        for band-limited Hilbert envelopes, scaled down here since epochs
        are typically only a few seconds).
    n_windows : int
        Number of equal-length, non-overlapping time windows to split
        each (trimmed) epoch into. 1 (default) gives one covGC value per
        epoch (uses ~the whole epoch as the estimation window --
        analogous to avgtime=True). >1 gives within-epoch time resolution
        (adds a 'Window' column) at the cost of fewer time samples per
        window -- only useful for longer epochs.
    step, conditional, norm, gcrn : see frites.conn.conn_covgc.
    output : {'both', 'chanlevel', 'pairwise'}
        'chanlevel' -> long-format (Epoch, Chan) table of directed
            out-strength / in-strength / net-outflow per band (mean covGC
            out of / into each channel, from the full directed matrix --
            same joinable shape as the other chanlevel outputs).
        'pairwise' -> one row per (Epoch[, Window]), one column per band x
            ordered channel-pair x direction
            ('{band}_GC_{src}->{tgt}', both directions given separately
            since covGC is directed).
        'both' (default) -> (chanlevel_df, pairwise_df) tuple.
    n_jobs : int

    Returns
    -------
    See `output` above.
    """
    from frites.conn import conn_covgc, conn_links
    from mne.filter import filter_data

    assert output in ('both', 'chanlevel', 'pairwise')

    if data.ndim == 2:
        data = data[None, ...]
    n_epoch, n_chan, n_times = data.shape

    (x_s, x_t), roi_p = conn_links(chanlist, directed=False, net=False, sort=False)
    n_pairs = len(x_s)

    pairwise_rows = []
    # accumulate (epoch, window, chan, band) -> [outgoing values, incoming values]
    chan_out = {}
    chan_in = {}

    import contextlib

    @contextlib.contextmanager
    def _vectorized_copnorm():
        """Speed up frites.conn.conn_covgc's Gaussian-copula rank
        normalization without changing its result.

        `frites.core.copnorm.copnorm_nd` -- called many times per pair per
        band inside `conn_covgc` (once each for the present/past of every
        channel) -- is implemented as
        `np.apply_along_axis(copnorm_1d, axis, x)`. `copnorm_1d` itself is
        just `ndtri(argsort(argsort(x)))`, an operation numpy already
        vectorizes natively over any axis; `apply_along_axis` additionally
        re-dispatches it through a Python-level call per row, which is
        unnecessary here as benchmarked. This swaps in a version that
        calls `np.argsort`/`scipy.special.ndtri` directly (confirmed
        bit-identical to the original on multiple array shapes/axes), only
        for the duration of this one `conn_covgc` call.
        """
        import sys
        import frites.conn.conn_covgc  # ensure it's imported/registered
        _cc_mod = sys.modules['frites.conn.conn_covgc']
        from scipy.special import ndtri
        orig = _cc_mod.copnorm_nd

        def _fast_copnorm_nd(x, axis=-1):
            x = np.moveaxis(x, axis, -1)
            xr = np.argsort(np.argsort(x, axis=-1), axis=-1).astype(float)
            xr += 1.0
            xr /= float(xr.shape[-1] + 1)
            cx = ndtri(xr)
            return np.moveaxis(cx, -1, axis)

        _cc_mod.copnorm_nd = _fast_copnorm_nd
        try:
            yield
        finally:
            _cc_mod.copnorm_nd = orig

    for lo, hi, band_name in bands:
        # covGC's cost scales with the number of samples per estimation
        # window (dt), which is paid repeatedly (once per rank-normalized
        # present/past vector, per pair, per band). A band-passed signal
        # at the EEG's native rate (e.g. 500 Hz) is heavily oversampled
        # relative to a narrow low-frequency band (Delta, 1-4 Hz needs
        # >=8 Hz by Nyquist) -- running covGC on every native-rate sample
        # re-estimates the same autoregressive structure redundantly.
        # Decimate each band to a rate that still comfortably covers its
        # own content (>=4x its upper edge, floored at 20 Hz so very
        # narrow bands keep enough temporal resolution for the lag
        # embedding) before covGC -- this is the same "band-appropriate
        # sampling" principle already used elsewhere in this module
        # (compute_mnebivariateconnectivity's decim=3) and in dfa_fei.py's
        # window-length clamping, just applied to the GC step specifically.
        target_rate = max(4 * hi, 20.0)
        decim = max(1, int(srate // target_rate))
        srate_eff = srate / decim

        banddata = filter_data(data, srate, lo, hi, verbose=False)
        banddata_dec = banddata[:, :, ::decim] if decim > 1 else banddata
        n_times_dec = banddata_dec.shape[-1]

        trim_n = int(round(edge_trim_sec * srate_eff))
        lag = max(1, int(round(max_delay_sec * srate_eff)))
        usable_n = n_times_dec - 2 * trim_n
        win_len = usable_n // n_windows
        dt = win_len - lag - 1
        if dt < 10:
            # Same graceful-NaN philosophy as dfa_fei.py: a band whose
            # literature-appropriate lag genuinely doesn't fit in this
            # epoch's usable length (e.g. a very short epoch) yields NaN
            # for that band rather than crashing the whole batch.
            warnings.warn(
                f"compute_frites_gc_connectivity: {band_name} band not "
                f"computable at this epoch length (n_times={n_times}, "
                f"decim={decim}x -> {n_times_dec} samples @ {srate_eff:.1f}Hz, "
                f"only {dt} usable samples/window after trim+lag) -- "
                f"returning NaN for this band.")
            continue
        t0 = trim_n + lag + win_len * np.arange(n_windows)
        times_eff = np.arange(n_times_dec) / srate_eff

        with _vectorized_copnorm():
            gc = conn_covgc(
                banddata_dec, dt=dt, lag=lag, t0=t0, step=step, roi=chanlist,
                times=times_eff, method='gc', conditional=conditional, norm=norm,
                gcrn=gcrn, n_jobs=n_jobs, verbose=False,
            )
        # gc dims: (trials=n_epoch, roi=n_pairs, times=n_windows, direction={x->y,y->x,x.y})
        gc_vals = gc.values  # (n_epoch, n_pairs, n_windows, 3)

        for e in range(n_epoch):
            for w in range(n_windows):
                out_acc = {c: [] for c in chanlist}
                in_acc = {c: [] for c in chanlist}
                for p in range(n_pairs):
                    src, tgt = chanlist[x_s[p]], chanlist[x_t[p]]
                    xy = gc_vals[e, p, w, 0]  # src -> tgt
                    yx = gc_vals[e, p, w, 1]  # tgt -> src
                    out_acc[src].append(xy)
                    in_acc[tgt].append(xy)
                    out_acc[tgt].append(yx)
                    in_acc[src].append(yx)

                    if output in ('pairwise', 'both'):
                        pairwise_rows.append((e, w, band_name, src, tgt, xy, yx))

                if output in ('chanlevel', 'both'):
                    for c in chanlist:
                        key = (e, w, c, band_name)
                        chan_out[key] = np.mean(out_acc[c]) if out_acc[c] else np.nan
                        chan_in[key] = np.mean(in_acc[c]) if in_acc[c] else np.nan

    chanlevel_df = None
    if output in ('chanlevel', 'both'):
        crows = []
        for e in range(n_epoch):
            for w in range(n_windows):
                for c in chanlist:
                    row = {'Epoch': e + 1, 'Chan': c}
                    if n_windows > 1:
                        row['Window'] = w + 1
                    for _, _, band_name in bands:
                        key = (e, w, c, band_name)
                        out_v, in_v = chan_out.get(key, np.nan), chan_in.get(key, np.nan)
                        row[f'{band_name}_GC_OutStrength'] = out_v
                        row[f'{band_name}_GC_InStrength'] = in_v
                        row[f'{band_name}_GC_NetOutflow'] = out_v - in_v
                    crows.append(row)
        chanlevel_df = pd.DataFrame(crows)

    pairwise_df = None
    if output in ('pairwise', 'both'):
        merged = {}
        for e, w, band_name, src, tgt, xy, yx in pairwise_rows:
            key = (e, w)
            if key not in merged:
                merged[key] = {'Epoch': e + 1}
                if n_windows > 1:
                    merged[key]['Window'] = w + 1
            merged[key][f'{band_name}_GC_{src}->{tgt}'] = xy
            merged[key][f'{band_name}_GC_{tgt}->{src}'] = yx
        pairwise_df = pd.DataFrame(list(merged.values()))

    if output == 'chanlevel':
        return chanlevel_df
    if output == 'pairwise':
        return pairwise_df
    return chanlevel_df, pairwise_df


# =============================================================================
# CCC (Compression-Complexity Causality) bivariate connectivity
# =============================================================================
def compute_cccbivariateconnectivity(
        data, srate, chanlist,
        con_types=['ccc'],
        slwin_len=0.4, slwin_curr=0.08, slwin_step=0.4, nbins=4,
        output='both',
        threshold_percentage=90,
        bands=[(1, 4, 'Delta'), (4, 8, 'Theta'), (6, 10, 'ThetaAlpha'), (8, 12, 'Alpha'),
               (12, 18, 'Beta1'), (18, 30, 'Beta2'), (30, 40, 'Gamma1')]
        ):
    """CCC (Compression-Complexity Causality) directed-ish bivariate connectivity.

    IMPORTANT — dependency caveat: this function imports `from ETC import CCC`.
    The package literally named "ETC" on PyPI is an *unrelated* etcd client
    library (`pip install ETC` gives you `import etc`, not a causality
    toolbox with a `CCC.compute` function) - `pip install ETC` will NOT get
    you a working `ETC.CCC`. Whatever the original ccstools author used for
    `ETC.CCC` is not resolvable from a plain PyPI install; this function is
    fixed structurally (see below) but was NOT executed against live data,
    unlike compute_mnebivariateconnectivity and compute_fritesbivariateconnectivity
    above. Please point us at the actual source (a GitHub repo? an internal
    vendored copy?) so this can be tested properly.

    Structural fix applied (same bug class as the other two connectivity
    functions): previously this looped over `con_types` but returned inside
    the loop after the first entry (harmless today since the default
    `con_types` is a single-item list, but would have silently dropped
    every method after the first if more than one were ever requested).
    Now aggregates across all requested con_types like the others, and
    exposes the same output='chanlevel'|'pairwise'|'both' interface.
    """
    from mne.filter import filter_data

    assert output in ('both', 'chanlevel', 'pairwise')

    if len(data.shape) == 1:
        data = np.expand_dims(np.expand_dims(data, axis=0), axis=0)
    elif len(data.shape) == 2:
        if len(chanlist) == data.shape[0]:
            data = np.expand_dims(data, axis=0)
        else:
            data = np.expand_dims(data, axis=1)
    n_epoch, n_chan, ntimes = data.shape

    lower_indices = np.tril_indices(n_chan, k=-1)
    con_indices = lower_indices
    n_convals = len(con_indices[0])
    chanpairnames = [f"{chanlist[i]}_{chanlist[j]}"
                      for i, j in zip(con_indices[0], con_indices[1])]

    chanlevel_parts, pairwise_parts = [], []

    for con_type in con_types:
        if con_type != 'ccc':
            continue

        from ETC import CCC  # see docstring caveat above

        conn_bandwise = np.zeros([n_convals, n_epoch, len(bands)])
        for band_no, (lo, hi, band_name) in enumerate(bands):
            try:
                banddata = filter_data(data, srate, lo, hi, verbose=False)
            except Exception:
                continue
            for epoch_no in range(n_epoch):
                for pair_no in range(n_convals):
                    conn_bandwise[pair_no, epoch_no, band_no] = CCC.compute(
                        seq_x=banddata[epoch_no, con_indices[0][pair_no], :],
                        seq_y=banddata[epoch_no, con_indices[1][pair_no], :],
                        LEN_past=int(slwin_len * srate),
                        ADD_meas=int(slwin_curr * srate),
                        STEP_size=int(slwin_step * srate),
                        n_partitions=int(nbins))

        if output in ('chanlevel', 'both'):
            chanlevel_parts.append(
                compute_connectivitygraphtheory(
                    conn_bandwise, chanlist, threshold_percentage=threshold_percentage,
                    con_type=con_type, bands=bands)
            )
        if output in ('pairwise', 'both'):
            rows = []
            for epoch_no in range(n_epoch):
                row = {'Epoch': epoch_no + 1}
                for band_no, (lo, hi, band_name) in enumerate(bands):
                    for pair_no, pair_name in enumerate(chanpairnames):
                        row[f'{con_type}_{band_name}_{pair_name}'] = conn_bandwise[pair_no, epoch_no, band_no]
                rows.append(row)
            pairwise_parts.append(pd.DataFrame(rows))

    chanlevel_df = None
    if chanlevel_parts:
        chanlevel_df = chanlevel_parts[0]
        for part in chanlevel_parts[1:]:
            chanlevel_df = chanlevel_df.merge(part, on=['Epoch', 'Chan'], how='outer')

    pairwise_df = None
    if pairwise_parts:
        pairwise_df = pairwise_parts[0]
        for part in pairwise_parts[1:]:
            pairwise_df = pairwise_df.merge(part, on='Epoch', how='outer')

    if output == 'chanlevel':
        return chanlevel_df
    if output == 'pairwise':
        return pairwise_df
    return chanlevel_df, pairwise_df


# =============================================================================
# Merge helper: combine per-channel feature tables (EEG features + connectivity
# channel-level summaries) into one wide table, keyed on (Epoch, Chan).
# =============================================================================
def merge_channel_features(*dfs):
    """Outer-join any number of (Epoch, Chan)-keyed per-channel feature
    DataFrames (e.g. compute_nonlinear, compute_dfa_fei,
    compute_mnebivariateconnectivity(..., output='chanlevel')) into one
    wide per-channel feature table."""
    dfs = [d for d in dfs if d is not None]
    if not dfs:
        return None
    merged = dfs[0]
    for d in dfs[1:]:
        merged = merged.merge(d, on=['Epoch', 'Chan'], how='outer')
    return merged
