import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, ifft
from multiprocessing import Pool, cpu_count
from functools import partial

def _process_frequency(fi, frex, s, wavtime, half_wave, n_conv, dataX, data_shape, num_trials, return_tf_all=True):
    """Helper function for parallel frequency processing"""
    # Create wavelet
    wavelet = np.exp(2j * np.pi * frex[fi] * wavtime) * np.exp(-wavtime**2 / (2 * s[fi]**2))
    waveletX = fft(wavelet, n_conv)
    waveletX = waveletX / np.max(waveletX)
    
    # Convolution
    as_signal = ifft(waveletX * dataX)
    
    # Flatten to 1D for proper slicing
    as_signal = as_signal.flatten()
    
    # Proper trimming to match MATLAB behavior
    # In MATLAB: as = as(half_wave+1:end-half_wave);
    as_signal = as_signal[half_wave:len(as_signal)-half_wave]
    
    # The result should have length = data_shape[0] * num_trials
    expected_length = data_shape[0] * num_trials
    if len(as_signal) != expected_length:
        # Trim or pad to match expected length
        if len(as_signal) > expected_length:
            as_signal = as_signal[:expected_length]
        else:
            # This shouldn't happen if the math is right, but just in case
            raise ValueError(f"Convolution result too short: {len(as_signal)} vs expected {expected_length}")
    
    # Reshape back to time × trials
    as_signal = as_signal.reshape(data_shape[0], num_trials)
    
    # Power
    pow_signal = np.abs(as_signal)**2
    tf_freq = np.mean(pow_signal, axis=1)
    
    # ITPC
    itpc_freq = np.abs(np.mean(np.exp(1j * np.angle(as_signal)), axis=1))
    
    # Return pow_signal only if needed
    if return_tf_all:
        return fi, tf_freq, pow_signal, itpc_freq
    else:
        return fi, tf_freq, None, itpc_freq

def wavelet_power(data, timestamps, freqs=(0.5, 220), fs=1250, num_frex=200,
                  range_cycles=(4, 12), normalization='none',
                  baseline=None, scaling='lin', mkplt=True, n_jobs=None,
                  dtype='float32', return_tf_all=True):
    """
    Computes wavelet spectrogram and ITPC for single- or multi-channel data.
    
    Parameters:
    -----------
    data : array_like
        Time × trials × channels (channels optional)
    timestamps : array_like
        Time vector
    freqs : tuple, optional
        Frequency range (default: (0.5, 220))
    fs : float, optional
        Sampling frequency (default: 1250)
    num_frex : int, optional
        Number of frequencies (default: 200)
    range_cycles : tuple, optional
        Range of cycles (default: (4, 12))
    normalization : str, optional
        Normalization method: 'none', 'z-score', 'decibel', 'maxpower' (default: 'none')
    baseline : tuple, optional
        Baseline window (default: [min(timestamps), max(timestamps)])
    scaling : str, optional
        Frequency scaling: 'lin' or 'log' (default: 'lin')
    mkplt : bool, optional
        Make plot (default: True)
    n_jobs : int, optional
        Number of parallel jobs. -1 uses all cores, None uses single core (default: None)
    dtype : str, optional
        Data type for arrays: 'float32' (memory efficient) or 'float64' (default: 'float32')
    return_tf_all : bool, optional
        Whether to return tf_all array. Set False to save memory (default: True)
    
    Returns:
    --------
    tf : ndarray
        freq × time × channels
    tf_all : ndarray or None
        freq × time × trials × channels (None if return_tf_all=False)
    itpc : ndarray
        freq × time × channels
    frex : ndarray
        frequencies used
    """
    
    # Handle default baseline
    if baseline is None:
        baseline = (np.min(timestamps), np.max(timestamps))
    
    # Detect channels - reshape if 2D
    if data.ndim == 2:
        data = data.reshape(data.shape[0], data.shape[1], 1)
    
    num_ch = data.shape[2]
    num_trials = data.shape[1]
    
    # Frequency parameters
    min_freq = freqs[0]
    max_freq = freqs[1]
    
    if scaling.lower() == 'log':
        frex = np.logspace(np.log10(min_freq), np.log10(max_freq), num_frex)
    else:
        frex = np.linspace(min_freq, max_freq, num_frex)
    
    # Wavelet parameters
    s = np.logspace(np.log10(range_cycles[0]), np.log10(range_cycles[-1]), num_frex) / (2 * np.pi * frex)
    wavtime = np.arange(-2, 2 + 1/np.round(fs), 1/np.round(fs))
    half_wave = (len(wavtime) - 1) // 2
    
    # FFT parameters
    n_wave = len(wavtime)
    n_data = data.shape[0] * num_trials
    n_conv = n_wave + n_data - 1
    
    # Set numpy dtype
    np_dtype = np.float32 if dtype == 'float32' else np.float64
    
    # Initialize outputs with channel dimension
    tf = np.zeros((num_frex, data.shape[0], num_ch), dtype=np_dtype)
    tf_all = np.zeros((num_frex, data.shape[0], num_trials, num_ch), dtype=np_dtype) if return_tf_all else None
    itpc = np.zeros((num_frex, data.shape[0], num_ch), dtype=np_dtype)
    
    # Handle parallel processing
    if n_jobs is None:
        use_parallel = False
    else:
        use_parallel = True
        if n_jobs == -1:
            n_jobs = cpu_count()
    
    # Multichannel loop
    for ch in range(num_ch):
        # Concatenate trials for this channel
        alldata = data[:, :, ch].reshape(1, -1)
        dataX = fft(alldata, n_conv)
        
        if use_parallel:
            # Parallel processing
            process_func = partial(_process_frequency, 
                                 frex=frex, s=s, wavtime=wavtime, half_wave=half_wave,
                                 n_conv=n_conv, dataX=dataX, data_shape=data.shape, 
                                 num_trials=num_trials, return_tf_all=return_tf_all)
            
            with Pool(n_jobs) as pool:
                results = pool.map(process_func, range(num_frex))
            
            # Collect results
            for fi, tf_freq, pow_signal, itpc_freq in results:
                tf[fi, :, ch] = tf_freq
                if return_tf_all and pow_signal is not None:
                    tf_all[fi, :, :, ch] = pow_signal
                itpc[fi, :, ch] = itpc_freq
        else:
            # Sequential processing (original)
            for fi in range(num_frex):
                # Create wavelet
                wavelet = np.exp(2j * np.pi * frex[fi] * wavtime) * np.exp(-wavtime**2 / (2 * s[fi]**2))
                waveletX = fft(wavelet, n_conv)
                waveletX = waveletX / np.max(waveletX)
                
                # Convolution
                as_signal = ifft(waveletX * dataX)
                
                # Flatten to 1D for proper slicing
                as_signal = as_signal.flatten()
                
                # Proper trimming to match MATLAB behavior
                as_signal = as_signal[half_wave:len(as_signal)-half_wave]
                
                # Ensure correct length
                expected_length = data.shape[0] * num_trials
                if len(as_signal) > expected_length:
                    as_signal = as_signal[:expected_length]
                
                # Reshape back to time × trials
                as_signal = as_signal.reshape(data.shape[0], num_trials)
                
                # Power
                pow_signal = np.abs(as_signal)**2
                tf[fi, :, ch] = np.mean(pow_signal, axis=1)
                if return_tf_all:
                    tf_all[fi, :, :, ch] = pow_signal
                
                # ITPC
                itpc[fi, :, ch] = np.abs(np.mean(np.exp(1j * np.angle(as_signal)), axis=1))
    
    # Normalization (applied channel-wise)
    baseline_window = [baseline[0], baseline[1]]
    baseidx = [np.argmin(np.abs(timestamps - baseline_window[0])), 
               np.argmin(np.abs(timestamps - baseline_window[1]))]
    
    tf_db = np.zeros_like(tf)
    norm_tf = np.zeros_like(tf)
    
    for ch in range(num_ch):
        basepow = tf[:, baseidx[0]:baseidx[1]+1, ch]
        
        tf_db[:, :, ch] = 10 * np.log10(tf[:, :, ch] / np.mean(basepow, axis=1, keepdims=True))
        
        mu = np.mean(basepow, axis=1, keepdims=True)
        sd = np.std(basepow, axis=1, keepdims=True)
        norm_tf[:, :, ch] = (tf[:, :, ch] - mu) / sd
    
    max_p = np.max(tf)
    
    # Plotting
    if mkplt:
        ch = 0  # default channel for plotting
        fig, ax = plt.subplots(figsize=(10, 6))
        
        if normalization == 'none':
            im = ax.contourf(timestamps, frex, tf[:, :, ch], levels=50, cmap='jet')
            cbar = plt.colorbar(im)
            cbar.set_label('Power [µV²]')
        elif normalization == 'z-score':
            im = ax.contourf(timestamps, frex, norm_tf[:, :, ch], levels=50, cmap='jet')
            cbar = plt.colorbar(im)
            cbar.set_label('Power [z-score]')
        elif normalization == 'decibel':
            im = ax.contourf(timestamps, frex, tf_db[:, :, ch], levels=50, cmap='jet')
            cbar = plt.colorbar(im)
            cbar.set_label('Power [dB]')
        elif normalization == 'maxpower':
            im = ax.contourf(timestamps, frex, tf[:, :, ch]/max_p, levels=50, cmap='jet')
            cbar = plt.colorbar(im)
            cbar.set_label('Power [a.u.]')
        
        ax.set_xlabel('Time [s]')
        ax.set_ylabel('Frequency [Hz]')
        
        if scaling.lower() == 'log':
            ax.set_yscale('log')
        
        plt.tight_layout()
        plt.show()
    
    return tf, tf_all, itpc, frex


def benchmark_parallel_vs_sequential(data, timestamps, **kwargs):
    """
    Benchmark parallel vs sequential processing
    
    Returns:
    --------
    times : dict
        Dictionary with 'sequential' and 'parallel' processing times
    """
    import time
    
    print("Benchmarking wavelet analysis...")
    print(f"Data shape: {data.shape}")
    print(f"Number of frequencies: {kwargs.get('num_frex', 200)}")
    
    # Sequential
    print("\nRunning sequential version...")
    start_time = time.time()
    tf_seq, _, _, _ = wavelet_power(data, timestamps, n_jobs=None, mkplt=False, **kwargs)
    seq_time = time.time() - start_time
    
    # Parallel
    print(f"Running parallel version ({cpu_count()} cores)...")
    start_time = time.time()
    tf_par, _, _, _ = wavelet_power(data, timestamps, n_jobs=-1, mkplt=False, **kwargs)
    par_time = time.time() - start_time
    
    # Verify results are similar
    max_diff = np.max(np.abs(tf_seq - tf_par))
    print(f"\nResults:")
    print(f"Sequential time: {seq_time:.2f} seconds")
    print(f"Parallel time: {par_time:.2f} seconds")
    print(f"Speedup: {seq_time/par_time:.1f}x")
    print(f"Max difference in results: {max_diff:.2e} (should be ~0)")
    
    return {'sequential': seq_time, 'parallel': par_time, 'speedup': seq_time/par_time}


def wavelet_band_power(data, timestamps, bands=None, fs=1250, baseline=None,
                       normalization='none', mkplt=True, n_jobs=None, dtype='float32'):
    """
    Computes wavelet power for predefined frequency bands (much more efficient than full spectrum).
    
    CORRECTED VERSION: Processes each trial separately to avoid edge artifacts from concatenation.
    
    Parameters:
    -----------
    data : array_like
        Time × trials × channels (channels optional)
    timestamps : array_like
        Time vector
    bands : list of tuples, optional
        Frequency bands as [(low, high), ...] (default: standard EEG bands)
    fs : float, optional
        Sampling frequency (default: 1250)
    baseline : tuple, optional
        Baseline window for normalization (default: [min(timestamps), max(timestamps)])
    normalization : str, optional
        Normalization method: 'none', 'z-score', 'decibel', 'maxpower' (default: 'none')
    mkplt : bool, optional
        Make plot (default: True)
    n_jobs : int, optional
        Number of parallel jobs. -1 uses all cores, None uses single core (default: None)
    dtype : str, optional
        Data type for arrays: 'float32' or 'float64' (default: 'float32')
    
    Returns:
    --------
    band_power : ndarray
        bands × time × trials × channels
    band_names : list
        Band names (e.g., ['Delta', 'Theta', ...])
    center_freqs : ndarray
        Center frequencies used for each band
    """
    
    # Default EEG frequency bands
    if bands is None:
        bands = [(0.5, 4), (4, 8), (8, 12), (12, 25), (25, 50), (50, 100)]
    
    band_names = ['Delta', 'Theta', 'Alpha', 'Beta', 'Low-Gamma', 'High-Gamma'][:len(bands)]
    
    # Calculate center frequencies (geometric mean) and appropriate cycles
    center_freqs = []
    cycles_per_band = []
    
    for low, high in bands:
        center_freq = np.sqrt(low * high)  # Geometric mean
        center_freqs.append(center_freq)
        
        # Adaptive cycles: more cycles for higher frequencies
        # Rule: cycles = 3 for delta, up to 10 for gamma
        if center_freq < 4:      # Delta
            cycles = 3
        elif center_freq < 8:    # Theta  
            cycles = 4
        elif center_freq < 12:   # Alpha
            cycles = 5
        elif center_freq < 25:   # Beta
            cycles = 6
        elif center_freq < 50:   # Low Gamma
            cycles = 8
        else:                    # High Gamma
            cycles = 10
            
        cycles_per_band.append(cycles)
    
    center_freqs = np.array(center_freqs)
    cycles_per_band = np.array(cycles_per_band)
    
    print(f"Processing {len(bands)} frequency bands (trial-by-trial method):")
    for i, ((low, high), name, cf, cyc) in enumerate(zip(bands, band_names, center_freqs, cycles_per_band)):
        print(f"  {name}: {low}-{high} Hz (center: {cf:.1f} Hz, {cyc} cycles)")
    
    # Handle default baseline
    if baseline is None:
        baseline = (np.min(timestamps), np.max(timestamps))
    
    # Detect channels - reshape if 2D
    if data.ndim == 2:
        data = data.reshape(data.shape[0], data.shape[1], 1)
    
    num_ch = data.shape[2]
    num_trials = data.shape[1]
    num_bands = len(bands)
    
    # Set numpy dtype
    np_dtype = np.float32 if dtype == 'float32' else np.float64
    
    # Initialize output: bands × time × trials × channels
    band_power = np.zeros((num_bands, data.shape[0], num_trials, num_ch), dtype=np_dtype)
    
    # Process each band
    for band_idx, (center_freq, cycles) in enumerate(zip(center_freqs, cycles_per_band)):
        print(f"\nProcessing band {band_idx+1}/{num_bands}: {band_names[band_idx]} ({center_freq:.1f} Hz)")
        
        # Wavelet parameters for this band
        s = cycles / (2 * np.pi * center_freq)  # Single value for this frequency
        wavtime = np.arange(-2, 2 + 1/np.round(fs), 1/np.round(fs))
        half_wave = (len(wavtime) - 1) // 2
        
        # FFT parameters  
        n_wave = len(wavtime)
        n_data = data.shape[0]  # Length of ONE trial (FIXED: was num_trials)
        n_conv = n_wave + n_data - 1
        
        # Create wavelet for this band
        wavelet = np.exp(2j * np.pi * center_freq * wavtime) * np.exp(-wavtime**2 / (2 * s**2))
        waveletX = fft(wavelet, n_conv)
        waveletX = waveletX / np.max(waveletX)
        
        # Process each channel
        for ch in range(num_ch):
            # FIXED: Process each trial SEPARATELY (not concatenated)
            for trial in range(num_trials):
                # Get single trial data
                trial_data = data[:, trial, ch]
                
                # FFT of single trial
                trial_dataX = fft(trial_data, n_conv)
                
                # Convolution
                as_signal = ifft(waveletX * trial_dataX)
                as_signal = as_signal.flatten()
                as_signal = as_signal[half_wave:len(as_signal)-half_wave]
                
                # Ensure correct length
                if len(as_signal) > len(trial_data):
                    as_signal = as_signal[:len(trial_data)]
                
                # Power for this trial
                pow_signal = np.abs(as_signal)**2
                band_power[band_idx, :, trial, ch] = pow_signal
    
    # Apply normalization if requested
    if normalization != 'none':
        baseline_window = [baseline[0], baseline[1]]
        baseidx = [np.argmin(np.abs(timestamps - baseline_window[0])), 
                   np.argmin(np.abs(timestamps - baseline_window[1]))]
        
        for band_idx in range(num_bands):
            for ch in range(num_ch):
                for trial in range(num_trials):
                    trial_data = band_power[band_idx, :, trial, ch]
                    basepow = trial_data[baseidx[0]:baseidx[1]+1]
                    
                    if normalization == 'decibel':
                        band_power[band_idx, :, trial, ch] = 10 * np.log10(trial_data / np.mean(basepow))
                    elif normalization == 'z-score':
                        mu = np.mean(basepow)
                        sd = np.std(basepow)
                        band_power[band_idx, :, trial, ch] = (trial_data - mu) / sd
    
    # Plotting
    if mkplt and num_ch > 0:
        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        axes = axes.flatten()
        
        ch = 0  # Plot first channel
        trial = 0  # Plot first trial
        
        for band_idx, (name, cf) in enumerate(zip(band_names, center_freqs)):
            if band_idx < 6:  # Only plot first 6 bands
                ax = axes[band_idx]
                power_data = band_power[band_idx, :, trial, ch]
                ax.plot(timestamps, power_data)
                ax.set_title(f'{name} ({cf:.1f} Hz)')
                ax.set_xlabel('Time [s]')
                ax.set_ylabel('Power')
                
        plt.tight_layout()
        plt.show()
    
    print(f"\n✅ Band power analysis complete!")
    print(f"Output shape: {band_power.shape} (bands × time × trials × channels)")
    
    return band_power, band_names, center_freqs

# alternative: standard bandpass filetering + hilbert transform
from scipy.signal import butter, filtfilt, hilbert

def bandpass_hilbert_power(data, bands=None, fs=1250):
    """
    Bandpass filtering + Hilbert transform to compute band power.
    """
    if bands is None:
        bands = [(0.5, 4), (4, 8), (8, 12), (12, 25), (25, 50), (50, 100)]
        
    power_data = np.zeros((len(bands), data.shape[0], data.shape[1], data.shape[2]))
    
    for band_idx, band in enumerate(bands):
        filtered = butter_bandpass(data, band, fs)
        analytic_signal = hilbert(filtered, axis=0)
        power = np.abs(analytic_signal)**2
        power_data[band_idx,:, :, :] = power
    
    return power_data

    
# Bandpass filtering function
def butter_bandpass(data, band, fs, order=3):
    """
    Designs a Butterworth bandpass filter and applies it to the data.
    Parameters:
    data : array_like
        Input signal (time × trials × channels) or (time × trials)
    band : tuple
        Frequency band (low, high)
    fs : float
        Sampling frequency
    order : int, optional
        Filter order (default: 3)
    Returns:
    filtered_data : array_like
        Filtered signal
    
    """

    filtered_data = np.zeros_like(data)
    
    nyq = 0.5 * fs
    low = band[0] / nyq
    high = band[1] / nyq
    b, a = butter(order, [low, high], btype='band')
    padlen = min(3 * max(len(a), len(b)) , data.shape[0]-1)  # Limit padlen to avoid warning
    if data.ndim == 2:
        filtered_data = filtfilt(b, a, data, padlen=padlen, axis=0)
        return filtered_data
    elif data.ndim == 3:
        for ch in range(data.shape[2]):
            filtered_data[:, :, ch] = filtfilt(b, a, data[:, :, ch], padlen=padlen, axis=0)
        return filtered_data
    else:
        raise ValueError("Data must be 2D or 3D array.")