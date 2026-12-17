"""Width characterization from an input Timeseries and signed crossing Timeseries."""

from time import perf_counter
import numpy as np

from model import storage
from tools import timeseries


def simulate_chirp_run(root, adc_name, chirp, noise_seed, empirical, chirp_cells, shape, run_index, keep_adc=False, fractions=None, on_progress=None):
    """Characterization only: simulate one chirp run with one seed, filling the per-cell power totals while simulating; self-contained for a worker process.

    fractions: shared list where this run writes its completed fraction at fractions[run_index]; on_progress: called after each update (main process only).
    """
    def progress(done, total):
        if fractions is not None: fractions[run_index] = done / total
        if on_progress is not None: on_progress()

    adc, _, _            = storage.load_adc_definition(root, adc_name)
    adc.verbose          = False
    adc.comps.noise.seed = noise_seed
    adc.reset()
    adc.load_input_signal(chirp)
    start_s = perf_counter()
    adc.run(fs_Hz=empirical.sampling_frequency_Hz, adaptive_sampling=empirical.adaptive_sampling, power_edges_s=chirp_cells["partition_time_s"], progress=progress if fractions is not None or on_progress is not None else False)  # Power averaged per input-cell segment while simulating.
    simulation_s                   = perf_counter() - start_s
    energy_J, time_s               = power_totals(adc.power, chirp_cells, shape)  # Exact: each segment lies in one fine cell.
    crossings                      = timeseries.Timeseries(f"Crossings {run_index + 1}", time=adc.get_eb_tx_s(), data=adc.get_eb_dirs(), f_Hz=None, time_dtype=np.float64)
    crossings.params["noise_seed"] = noise_seed
    run = {"crossings": crossings, "energy_J": energy_J, "time_s": time_s}
    return {"run": run, "simulation_s": simulation_s, "adc": adc if keep_adc else None}  # The ADC is only kept in the main process, for plotting.


def interval_records(input_signal, crossings):
    """Return (ending input voltage, average input slope, width, event direction) tuples."""
    voltage = np.interp(crossings.time, input_signal.time, input_signal.data)
    records = []
    for index in range(len(crossings.time) - 1):
        if crossings.data[index] != crossings.data[index + 1]: continue
        dt_s      = crossings.time[index + 1] - crossings.time[index]
        slope_V_s = (voltage[index + 1] - voltage[index]) / dt_s
        width_V   = abs(slope_V_s) * dt_s
        direction = int(crossings.data[index + 1])
        records.append((float(voltage[index + 1]), float(slope_V_s), float(width_V), direction))
    return records


def bin_limits(centers, mirrored=False, logarithmic=False):
    """Return left-inclusive histogram limits with the supplied positive values as bin centers."""
    centers = np.asarray(centers, dtype=float)
    if logarithmic: midpoints = np.sqrt(centers[:-1] * centers[1:])   # Geometric middle of logarithmically spaced centers.
    else: midpoints = (centers[:-1] + centers[1:]) / 2                # Arithmetic middle of linearly spaced centers.
    limits = np.concatenate(([-np.inf], midpoints, [np.inf]))         # The outermost bins extend to +-infinity.
    if mirrored:
        positive = np.concatenate(([0], midpoints, [np.inf]))         # The innermost bins extend to zero.
        limits   = np.concatenate((-positive[::-1][:-1], positive))   # Drop the duplicated zero edge when mirroring.
    return limits


def input_cell_indices(input_signal, time_s, amplitude_limits, slope_limits):
    """Assign input voltage and its right-hand piecewise-linear slope to fine-grid cells."""
    segment = np.clip(np.searchsorted(input_signal.time, time_s, side="right") - 1, 0, len(input_signal.time) - 2)
    slopes  = np.diff(input_signal.data) / np.diff(input_signal.time)
    voltage = np.interp(time_s, input_signal.time, input_signal.data)
    return np.column_stack((np.searchsorted(amplitude_limits, voltage, side="right") - 1, np.searchsorted(slope_limits, slopes[segment], side="right") - 1)).astype(np.int32)


def assign_run_cells(input_signal, simulation_time_s, amplitude_limits, slope_limits):
    """Map simulation timestamps and exact input-cell residence intervals onto the same fine grid."""
    time_s   = np.asarray(simulation_time_s, dtype=np.float64)
    start    = input_signal.time[:-1]
    duration = np.diff(input_signal.time)
    voltage  = input_signal.data[:-1]
    change   = np.diff(input_signal.data)
    moving   = change != 0
    cuts     = [time_s[[0, -1]], input_signal.time]
    for boundary in amplitude_limits[1:-1]:
        fraction = (boundary - voltage[moving]) / change[moving]
        inside   = (fraction > 0) & (fraction < 1)
        cuts.append(start[moving][inside] + fraction[inside] * duration[moving][inside])
    partition = np.unique(np.concatenate(cuts))
    partition = partition[(partition >= time_s[0]) & (partition <= time_s[-1])]
    midpoints = partition[:-1] + np.diff(partition) / 2
    return {"time_s": time_s, "indices": input_cell_indices(input_signal, time_s, amplitude_limits, slope_limits), "partition_time_s": partition, "partition_indices": input_cell_indices(input_signal, midpoints, amplitude_limits, slope_limits)}


def cell_time_totals(cell_assignments, shape):
    """Sum exact piecewise-linear input residence times in each amplitude/slope cell."""
    duration = np.diff(cell_assignments["partition_time_s"])
    cells    = cell_assignments["partition_indices"]
    flat     = np.ravel_multi_index(cells.T, shape)
    return np.bincount(flat, weights=duration, minlength=np.prod(shape)).reshape(shape)


def crossing_cells(crossings, run_cells):
    """Look up the ending-crossing cells for the same pairs accepted by interval_records."""
    endings = crossings.time[1:][crossings.data[:-1] == crossings.data[1:]]
    indices = np.searchsorted(run_cells["time_s"], endings)
    if not np.array_equal(run_cells["time_s"][indices], endings): raise ValueError("Crossings must coincide with saved simulation timestamps")
    return run_cells["indices"][indices]


def ending_cells(input_signal, crossings, amplitude_limits, slope_limits):
    """Assign the ending crossing of each pair accepted by interval_records to a fine-grid cell, directly from the input."""
    endings = crossings.time[1:][crossings.data[:-1] == crossings.data[1:]]
    return input_cell_indices(input_signal, endings, amplitude_limits, slope_limits)


def power_intervals(power, run_cells):
    """Split native left-held power at input-cell boundaries, retaining each duration."""
    partition = run_cells["partition_time_s"]
    if power is None: raise ValueError("This ADC has no power model; its definition must pass power_parameters to LC_ADC")
    if power.time[0] > partition[0] or power.time[-1] < partition[-1]: raise ValueError("Power must cover the complete input-cell partition")
    time_s    = np.unique(np.concatenate((partition, power.time[(power.time >= partition[0]) & (power.time <= partition[-1])])))
    duration  = np.diff(time_s)
    indices   = np.searchsorted(partition, time_s[:-1], side="right") - 1
    cells     = run_cells["partition_indices"][indices]
    watts     = power.data[np.searchsorted(power.time, time_s[:-1], side="right") - 1]
    return watts, duration, cells


def power_totals(power, run_cells, shape):
    """Integrate left-held power and residence time using the saved fine-grid input partition."""
    watts, duration, cells = power_intervals(power, run_cells)
    flat                   = np.ravel_multi_index(cells.T, shape)
    exposure               = np.bincount(flat, weights=duration, minlength=np.prod(shape)).reshape(shape)
    energy                 = np.bincount(flat, weights=watts * duration, minlength=np.prod(shape)).reshape(shape)
    return energy, exposure


def power_group_indices(shape, slope_limits, ratio):
    """Locate neighboring power groups without merging opposite slope signs."""
    if int(ratio) != ratio or ratio < 1: raise ValueError("Power bin ratio must be a positive integer")
    ratio    = int(ratio)
    zero     = int(np.searchsorted(slope_limits, 0))
    rows     = np.arange(0, shape[0], ratio)
    negative = np.arange(zero, 0, -ratio)[::-1]
    columns  = np.unique(np.concatenate(([0], negative, np.arange(zero, shape[1], ratio))))
    return rows, columns


def pool_power_totals(values, slope_limits, ratio):
    """Sum neighboring input cells, preserving any trailing power-bin axis."""
    rows, columns = power_group_indices(values.shape, slope_limits, ratio)
    return np.add.reduceat(np.add.reduceat(values, rows, axis=0), columns, axis=1)


def coarse_power(energy_J, exposure_s, amplitude_limits, slope_limits, ratio):
    """Pool energy and residence time over adjacent cells without merging opposite slope signs."""
    rows, columns = power_group_indices(energy_J.shape, slope_limits, ratio)
    energy        = pool_power_totals(energy_J, slope_limits, ratio)
    exposure      = pool_power_totals(exposure_s, slope_limits, ratio)
    power         = np.divide(energy, exposure, out=np.full_like(energy, np.nan), where=exposure > 0)
    amplitudes    = np.asarray(amplitude_limits)[np.append(rows, energy_J.shape[0])]
    slopes        = np.asarray(slope_limits)[np.append(columns, energy_J.shape[1])]
    return power, energy, exposure, amplitudes, slopes


def majority_direction(cell):
    """Keep only the intervals of a cell's most frequent direction; a tie keeps both."""
    directions = np.asarray([record[3] for record in cell])
    up, down   = np.count_nonzero(directions == 1), np.count_nonzero(directions == -1)
    if up == down: return cell
    return [record for record in cell if record[3] == (1 if up > down else -1)]


def group_records(records, amplitude_edges_V, slope_edges_V_s, return_reasons=False, cell_indices=None, majority=True):
    """Assign records to left-inclusive cells; keep each cell's majority direction (or none if majority=False); empty mixed cells."""
    cells   = [[[] for _ in range(len(slope_edges_V_s) - 1)] for _ in range(len(amplitude_edges_V) - 1)]
    reasons = [[None for cell in row] for row in cells]
    for record_index, record in enumerate(records):
        if cell_indices is None:
            amplitude_index = np.searchsorted(amplitude_edges_V, record[0], side="right") - 1
            slope_index     = np.searchsorted(slope_edges_V_s, record[1], side="right") - 1
        else:
            amplitude_index, slope_index = cell_indices[record_index]
        cells[amplitude_index][slope_index].append(record)
    for amplitude_index, row in enumerate(cells):
        for index, cell in enumerate(row):
            cell       = majority_direction(cell) if majority else cell
            row[index] = cell
            directions = {record[3] for record in cell}
            widths     = [record[2] for record in cell]
            if not cell: reasons[amplitude_index][index] = "no crossings"
            elif len(directions) != 1: reasons[amplitude_index][index] = "mixed crossings"
            elif not np.all(np.isfinite(widths)): reasons[amplitude_index][index] = "nonfinite widths"
            if reasons[amplitude_index][index] is not None: row[index] = []
    return (cells, reasons) if return_reasons else cells


def cell_statistics(cells):
    """Compute exact signed-width medians and population standard deviations in defined cells."""
    medians_V = np.full((len(cells), len(cells[0])), np.nan)
    sigma_V   = np.full_like(medians_V, np.nan)
    for amplitude_index, row in enumerate(cells):
        for slope_index, cell in enumerate(row):
            if not cell: continue
            widths = np.asarray([record[2] * record[3] for record in cell])
            medians_V[amplitude_index, slope_index] = np.median(widths)
            sigma_V[amplitude_index, slope_index]   = np.std(widths, ddof=0)
    return medians_V, sigma_V


def median_width(cells):
    """Return the median of defined cells' median widths, or None when there are none."""
    medians = [np.median([record[2] for record in cell]) for row in cells for cell in row if cell]
    return float(np.median(medians)) if medians else None


def width_bin_centers(nominal_width_V, range_nominal, bins_n):
    """Return evenly spaced |width| bin centers covering 0 to range_nominal nominal widths."""
    step_V = range_nominal * nominal_width_V / bins_n
    return (np.arange(bins_n) + 0.5) * step_V


def width_bin_limits(width_centers_V):
    """Return |width| limits: the first bin starts at zero and the last bin extends to +inf (it also counts wider intervals)."""
    limits    = bin_limits(width_centers_V)
    limits[0] = 0
    return limits


def width_histograms(cells, width_centers_V):
    """Histogram each cell's |width| on the fixed width bins and recover signed edges from each cell's event direction."""
    counts        = [[None for cell in row] for row in cells]
    width_edges_V = [[None for cell in row] for row in cells]
    directions    = [[None for cell in row] for row in cells]
    limits_V      = width_bin_limits(width_centers_V)
    for amplitude_index, row in enumerate(cells):
        for slope_index, cell in enumerate(row):
            if not cell: continue
            widths    = np.abs([record[2] for record in cell])
            direction = cell[0][3]
            counts[amplitude_index][slope_index]        = np.histogram(widths, bins=limits_V)[0]
            # DOWN edges descend: retain the original width-bin order and its counts.
            width_edges_V[amplitude_index][slope_index] = direction * limits_V
            directions[amplitude_index][slope_index]    = direction
    return counts, width_edges_V, directions


def normalize_histograms(counts, globally=False):
    """Normalize by defined cells' global count or by each cell's own count."""
    total  = sum(int(cell.sum()) for row in counts for cell in row if cell is not None)
    matrix = [[None for cell in row] for row in counts]
    for amplitude_index, row in enumerate(counts):
        for slope_index, cell in enumerate(row):
            if cell is None or not cell.sum(): continue
            denominator = total if globally else int(cell.sum())
            matrix[amplitude_index][slope_index] = cell / denominator
    return matrix
