"""Width characterization from an input Timeseries and signed crossing Timeseries."""

import numpy as np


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


def group_records(records, amplitude_edges_V, slope_edges_V_s, return_reasons=False):
    """Assign records to left-inclusive cells and empty cells with mixed event directions."""
    cells   = [[[] for _ in range(len(slope_edges_V_s) - 1)] for _ in range(len(amplitude_edges_V) - 1)]
    reasons = [[None for cell in row] for row in cells]
    for record in records:
        amplitude_index = np.searchsorted(amplitude_edges_V, record[0], side="right") - 1
        slope_index     = np.searchsorted(slope_edges_V_s, record[1], side="right") - 1
        cells[amplitude_index][slope_index].append(record)
    for amplitude_index, row in enumerate(cells):
        for index, cell in enumerate(row):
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


def width_histograms(cells, baseline_width_V, deviation_edges):
    """Histogram normalized deviations and recover signed edges from each cell's event direction."""
    counts        = [[None for cell in row] for row in cells]
    width_edges_V = [[None for cell in row] for row in cells]
    directions    = [[None for cell in row] for row in cells]
    if baseline_width_V is None or baseline_width_V == 0 or not np.isfinite(baseline_width_V): return counts, width_edges_V, directions
    for amplitude_index, row in enumerate(cells):
        for slope_index, cell in enumerate(row):
            if not cell: continue
            widths    = np.asarray([record[2] for record in cell])
            deviation = (widths - baseline_width_V) / baseline_width_V
            direction = cell[0][3]
            counts[amplitude_index][slope_index]        = np.histogram(deviation, bins=deviation_edges)[0]
            # DOWN edges descend: retain the original deviation-bin order and its counts.
            width_edges_V[amplitude_index][slope_index] = direction * baseline_width_V * (deviation_edges + 1)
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
