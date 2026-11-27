"""Render the forward electron diagnostics with an optional cut at a radial gap."""

import argparse
from dataclasses import dataclass, field, replace
import fcntl
import json
import os
from pathlib import Path

import electron_cuts as electrons
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

combined = electrons.combined
square = combined.square
plots = electrons.plots
NEAR_AXIS_UM = 2.0
RADIAL_BIN_UM = 0.25
MIN_GAP_UM = 1.0
METRICS = (
    'charge_pC', 'normalised_emittance_x_mm_mrad', 'normalised_emittance_y_mm_mrad',
)
SUBFOLDER = '10_radial_cut'
MIN_INNER_FRACTION = 0.05


def radial_gap(radius, charge):
    """Find the first empty radial interval outside the near-axis core."""
    near = radius <= NEAR_AXIS_UM
    weights = charge[near]
    if not len(weights) or weights.sum() ** 2 / (weights @ weights) < combined.MIN_EFFECTIVE_COUNT:
        return None
    occupied = np.unique(np.floor(radius / RADIAL_BIN_UM).astype(int))
    lows = np.maximum(NEAR_AXIS_UM, (occupied[:-1] + 1) * RADIAL_BIN_UM)
    highs = occupied[1:] * RADIAL_BIN_UM
    candidates = np.flatnonzero(highs - lows >= MIN_GAP_UM)
    if candidates.size:
        i = candidates[0]
        return float(lows[i]), float(highs[i])
    return None


def low_charge_radial_gap(radius, charge, max_gap_charge):
    """Find the first weakly occupied 1 µm interval before any outer charge."""
    weights = charge[radius <= NEAR_AXIS_UM]
    if not np.any(weights > 0) or weights.sum() ** 2 < combined.MIN_EFFECTIVE_COUNT * (weights @ weights):
        return None
    bins = np.floor(radius / RADIAL_BIN_UM).astype(int)
    charge_by_bin = np.bincount(bins, weights=charge)
    cumulative = np.r_[0., charge_by_bin.cumsum()]
    width = round(MIN_GAP_UM / RADIAL_BIN_UM)
    starts = np.arange(round(NEAR_AXIS_UM / RADIAL_BIN_UM), len(cumulative) - width)
    ends = starts + width
    inside = cumulative[starts]
    gap_charge = cumulative[ends] - inside
    last_occupied = np.flatnonzero(charge_by_bin > 0)[-1]
    min_inner = MIN_INNER_FRACTION * cumulative[-1]
    valid = np.flatnonzero((gap_charge <= max_gap_charge)
                           & (inside >= min_inner) & (ends <= last_occupied))
    if valid.size:
        i = valid[0]
        return float(starts[i] * RADIAL_BIN_UM), float(ends[i] * RADIAL_BIN_UM)
    return None


def comparison_metrics(values):
    result = {field: values[field] for field in METRICS}
    if values['effective_macroparticles'] < combined.MIN_EFFECTIVE_COUNT:
        for field in METRICS[1:]:
            result[field] = np.nan
    return result


def analyse(particles, frame, case, config, make_map, *, minimum_energy,
            gap_charge_percent=None, selection=None):
    if selection is None:
        selection = combined.select(particles, frame, minimum_energy=minimum_energy)
    radius = np.hypot(particles['x'], particles['y'])
    q = particles['q']
    rows = []
    evolution = []
    uncut = []
    filtered_masks = {}
    scopes = [(electrons.REFERENCE, selection.energetic)]
    if selection.gap is not None:
        scopes.append((electrons.ISOLATED, selection.isolated))
    distance = frame.laser_um - config['p_zmin'] * 1e6
    available = selection.cut.resolved
    max_gap_charge = None if gap_charge_percent is None else (
        q[selection.energetic].sum() * gap_charge_percent / 100.)
    for scope, mask in scopes:
        gap = None
        if available:
            gap = (radial_gap(radius[mask], q[mask]) if max_gap_charge is None else
                   low_charge_radial_gap(radius[mask], q[mask], max_gap_charge))
        limit = sum(gap) / 2 if gap else np.nan
        filtered = mask & (radius <= limit) if gap else mask
        filtered_masks[scope] = filtered
        before_values = electrons.beam_metrics(particles, mask)
        if not available:
            before_values = dict.fromkeys(before_values, np.nan)
        after_values = electrons.beam_metrics(particles, filtered) if gap else before_values
        before = comparison_metrics(before_values)
        after = comparison_metrics(after_values)
        low, high = gap or (np.nan, np.nan)
        rows.append(dict(case=case, iteration=frame.iteration, distance_um=distance,
                         selection=scope, xi_resolved=available,
                         minimum_K_MeV=minimum_energy,
                         radial_gap_low_um=low, radial_gap_high_um=high, radial_cut_um=limit,
                         uz_cut=selection.threshold,
                         **{f'before_{k}': v for k, v in before.items()},
                         **{f'after_{k}': v for k, v in after.items()},
                         **{f'delta_{k}': after[k] - before[k] for k in METRICS}))
        base = dict(
            case=case, iteration=frame.iteration, distance_from_entrance_um=distance,
            selection=scope if available else electrons.UNRESOLVED,
            minimum_K_MeV=minimum_energy,
            radial_gap_low_um=low, radial_gap_high_um=high, radial_cut_um=limit,
            uz_cut=selection.threshold if scope == electrons.ISOLATED else np.nan,
        )
        if gap_charge_percent is not None:
            gap_record = dict(
                max_gap_charge_percent=gap_charge_percent,
                max_gap_charge_pC=max_gap_charge if available else np.nan,
                gap_charge_pC=float(q[mask & (radius >= low) & (radius < high)].sum())
                if gap else np.nan,
                min_inner_charge_percent=100 * MIN_INNER_FRACTION,
            )
            rows[-1].update(gap_record)
            base.update(gap_record)
        evolution.append(dict(base, **after_values, **electrons.figure_of_merit(after_values)))
        uncut.append(dict(base, **before_values, **electrons.figure_of_merit(before_values)))
    panel = None
    phase = None
    if make_map:
        # Match the charge threshold used for the radial cut; the momentum
        # separator is independently found by the existing longitudinal method.
        mask = selection.energetic
        r_edges = np.arange(2 + int(radius[mask].max(initial=2.) / RADIAL_BIN_UM)) * RADIAL_BIN_UM
        u_edges = 1 + 3 * np.arange(2 + int((particles['uz'][mask].max(initial=1.) - 1) / 3))
        hist = np.histogram2d(radius[mask], particles['uz'][mask], (r_edges, u_edges),
                              weights=q[mask])[0].T
        panel = (case, distance, r_edges, u_edges, hist, rows)
        selected = replace(selection, energetic=filtered_masks[electrons.REFERENCE],
                           isolated=filtered_masks.get(electrons.ISOLATED, selection.isolated))
        if gap_charge_percent is not None:
            selected = replace(selected, gap=None, threshold=None)
        snap = square.Snapshot(case, config, frame, square.accelerating_interval(frame),
                               {}, '', [], None)
        phase = combined.Panel(snap, cut=selected.cut, gap=selected.gap,
                               threshold=selected.threshold,
                               longitudinal=combined.thin_phase(particles, frame, selected))
    return rows, evolution, uncut, panel, phase


def render_map(folder, step, panels, minimum_energy):
    title = f'Radius and momentum within the leading window · K ≥ {minimum_energy:g} MeV · iteration {step}'
    fig, axes = square.square(title, 'Normalised longitudinal momentum, u_z')
    fig.supxlabel('Mirrored radius, ±r (µm)')
    fig.get_layout_engine().set(rect=(0, 0, 1, .91))
    maximum = max(p[4].max() for p in panels)
    norm = combined.norm_for(maximum)
    for ax, (case, distance, r_edges, u_edges, hist, rows) in zip(axes, panels, strict=True):
        mirrored_edges = np.r_[-r_edges[:0:-1], r_edges]
        mirrored_hist = np.concatenate((hist[:, ::-1], hist), axis=1)
        image = ax.pcolormesh(mirrored_edges, u_edges, np.ma.masked_less_equal(mirrored_hist, 0),
                              cmap='magma_r', norm=norm)
        ax.set_title(f'{case} · {distance:.1f} µm')
        limit = rows[0]['radial_cut_um']
        if np.isfinite(limit):
            ax.axvline(-limit, color='#00775b', lw=1.5)
            ax.axvline(limit, color='#00775b', lw=1.5)
        if len(rows) > 1:
            threshold = rows[1]['uz_cut']
            ax.axhline(threshold, color='#2851a3', ls=':', lw=1.5)
            limit = rows[1]['radial_cut_um']
            if np.isfinite(limit):
                ax.vlines((-limit, limit), threshold, u_edges[-1], color='#b31b62', lw=1.5)
        if not rows[0]['xi_resolved']:
            ax.text(.5, .55, 'ξ window unresolved', transform=ax.transAxes, ha='center')
    max_radius = max(p[2][-1] for p in panels)
    axes[0].set_xlim(-max_radius, max_radius)
    axes[0].set_ylim(1, max(p[3][-1] for p in panels))
    fig.colorbar(image, ax=list(axes), label='Charge per radial bin (pC)')
    fig.legend(handles=[
        Line2D([], [], color='#00775b', label='Radial cut in full window'),
        Line2D([], [], color='#2851a3', ls=':', label='Momentum cut'),
        Line2D([], [], color='#b31b62', label='Radial cut in isolated core'),
    ], loc='upper center', bbox_to_anchor=(.5, .95), ncols=3, frameon=False, fontsize=8)
    square.save(fig, folder / f'radius_momentum_{step:05d}.png')


def render_differences(folder, data):
    names = ('Charge change (pC)', 'Emittance x change (mm·mrad)', 'Emittance y change (mm·mrad)')
    for scope, title, filename in (
        (electrons.REFERENCE, 'Full longitudinal window', 'radial_cut_full_window.png'),
        (electrons.ISOLATED, 'Momentum-isolated core', 'radial_cut_isolated_core.png'),
    ):
        fig, axes = plots.summary_axes(names, '', 'Distance from plasma entrance (µm)')
        fig.suptitle(f'{title} · after radial cut minus before', y=.985, fontsize=14)
        fig.get_layout_engine().set(rect=(0, 0, 1, .89))
        subset = data.loc[data.selection.eq(scope)].sort_values('iteration')
        for label, (color, _) in zip(data.case.unique(), plots.CASE_STYLES, strict=True):
            case = subset.loc[subset.case.eq(label)]
            if case.xi_resolved.any():
                distances = data.loc[data.case.eq(label) & data.selection.eq(electrons.REFERENCE)]
                distances = distances.sort_values('iteration').set_index('iteration').distance_um
                case = case.set_index('iteration').reindex(distances.index)
                for ax, key in zip(axes, METRICS, strict=True):
                    ax.plot(distances, case[f'delta_{key}'], color=color, label=label,
                            marker='.', markersize=3)
        for ax in axes:
            ax.axhline(0, color='.65', lw=.8, zorder=0)
        handles, labels = axes[0].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .95),
                       ncols=4, frameon=False, fontsize=8)
        else:
            axes[0].text(.5, .65, 'No momentum-isolated core resolved', transform=axes[0].transAxes,
                         ha='center')
        plots.finish(fig, folder / filename)


@dataclass
class Results:
    subfolder: str
    gap_charge_percent: float | None
    maps: dict
    phases: dict
    rows: list = field(default_factory=list)
    tables: dict = field(default_factory=dict)
    uncut_tables: dict = field(default_factory=dict)


def write_results(folder, result, plot_config, span, minimum_energy):
    folder.mkdir()
    data = pd.DataFrame.from_records(result.rows)
    scope_names = {name: name.removesuffix('K20') + f'K{minimum_energy:g}'
                   for name in (electrons.REFERENCE, electrons.ISOLATED)}
    data.replace({'selection': scope_names}).to_csv(
        folder / 'radial_cut_evolution.csv', index=False, na_rep='')
    for filename, series in (('radial_cut_beam_metrics.csv', result.tables),
                             ('before_radial_cut_beam_metrics.csv', result.uncut_tables)):
        pd.concat(series.values(), ignore_index=True).replace({'selection': scope_names}).to_csv(
            folder / filename, index=False, na_rep='')
    percent = result.gap_charge_percent
    if percent is None:
        electrons.draw_metrics(folder, result.uncut_tables, plot_config, span,
                               minimum_energy=minimum_energy, radial_tables=result.tables)
    else:
        selected = {label: table.loc[table.selection.ne(electrons.ISOLATED)]
                    for label, table in result.tables.items()}
        electrons.draw_metrics(folder, selected, plot_config, span, minimum_energy=minimum_energy,
                               title_note=f' · gap charge ≤ {percent:g}%')
    phase_folder = folder / '02_Longitudinal_phase_space'
    phase_folder.mkdir()
    phase_max = max(hist.max() for group in result.phases.values() for phase, _ in group
                    for hist, _ in phase.longitudinal[1])
    norm = combined.norm_for(phase_max)
    for step, group in result.phases.items():
        panels, limits = zip(*group)
        for index in (0, 1):
            combined.phase_grid(panels, step, index, norm, phase_folder,
                                radial_limits=limits, minimum_energy=minimum_energy,
                                gap_charge_percent=percent)
    for step, panels in result.maps.items():
        render_map(folder, step, panels, minimum_energy)
    render_differences(folder, data)
    return int(data.radial_cut_um.notna().sum())


def run(project, minimum_energy=combined.ENERGY_MIN, gap_charge_percentages=()):
    if not np.isfinite(minimum_energy) or minimum_energy <= 0:
        raise ValueError('The minimum energy must be finite and positive.')
    percentages = tuple(sorted(set(gap_charge_percentages)))
    if any(not np.isfinite(value) or not 0 < value < 100 for value in percentages):
        raise ValueError('Each maximum gap charge percentage must be between 0 and 100.')
    subfolder = SUBFOLDER if minimum_energy == combined.ENERGY_MIN else f'{SUBFOLDER}_K{minimum_energy:g}'
    variants = [(subfolder, None)] if not percentages else [
        (subfolder + '_gap_' + f'{value:g}'.replace('.', 'p') + 'pct', value)
        for value in percentages
    ]
    result_root = project / 'results'
    parent = result_root / '02_comparisons'
    output = parent / '02_restricted_injection' / combined.RESULT_NAME
    if not output.exists() and (parent / combined.RESULT_NAME).is_dir():
        output = parent / combined.RESULT_NAME
    electrons_folder = output / '03_electrons'
    destinations = [electrons_folder / name for name, _ in variants]
    if any(p.is_symlink() for p in (output, electrons_folder, *destinations)):
        raise ValueError(f'Symbolic link in the results destination: {electrons_folder}')
    fd = os.open(result_root, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        source = json.loads((output / 'source.json').read_text())
        labels = (*square.CASES.values(), square.UNRESTRICTED)
        common = set.intersection(*(set(source['runs'][label]['saved_iterations'])
                                    for label, _, _ in labels))
        if not common:
            raise ValueError('No common saved iterations for the radial maps.')
        steps = sorted(({*square.PHASE_STEPS, max(common)}) & common)
        results = [Results(name, percent, {step: [] for step in steps}, {step: [] for step in steps})
                   for name, percent in variants]
        for case_index, (label, default, profile) in enumerate(labels):
            info = source['runs'][label]
            run_path = Path(info['run']).expanduser()
            if not run_path.is_dir():
                run_path = project / 'runs' / default
            config = square.run_config(run_path, profile)
            if not case_index:
                plot_config = config
            evolution_rows = [[] for _ in results]
            uncut_rows = [[] for _ in results]
            paths = {step: square.snapshot_path(run_path, step)
                     for step in sorted(set(info['saved_iterations']))}
            print(f'{label} · {len(paths)} saved snapshots', flush=True)
            with square.selected_series(paths) as series:
                for index, (step, path) in enumerate(paths.items(), 1):
                    stamp = combined.file_stamp(path)
                    frame = square.read_frame(series, step, config, save_maps=False)
                    particles = square.nitrogen_snapshot(path, step)
                    selection = combined.select(particles, frame, minimum_energy=minimum_energy)
                    for result, evolution_list, uncut_list in zip(results, evolution_rows, uncut_rows):
                        paired, evolution, uncut, panel, phase = analyse(
                            particles, frame, label, config, step in steps, minimum_energy=minimum_energy,
                            gap_charge_percent=result.gap_charge_percent, selection=selection)
                        result.rows.extend(paired)
                        evolution_list.extend(evolution)
                        uncut_list.extend(uncut)
                        if panel is not None:
                            result.maps[step].append(panel)
                            plotted = paired[0] if result.gap_charge_percent is not None else paired[-1]
                            result.phases[step].append((phase, plotted['radial_cut_um']))
                    del particles
                    if combined.file_stamp(path) != stamp:
                        raise ValueError(f'Snapshot changed while being read: {path}')
                    if index % 50 == 0 or index == len(paths):
                        print(f'  {index}/{len(paths)}', flush=True)
            for result, evolution_list, uncut_list in zip(results, evolution_rows, uncut_rows):
                result.tables[label] = pd.DataFrame.from_records(evolution_list)
                result.uncut_tables[label] = pd.DataFrame.from_records(uncut_list)
        counts = []
        with electrons.staged_results(electrons_folder) as stage:
            for result in results:
                print(f'Rendering {result.subfolder}', flush=True)
                counts.append(write_results(stage / result.subfolder, result, plot_config,
                                            source.get('shared_distance_um'), minimum_energy))
    finally:
        os.close(fd)
    for result, count in zip(results, counts):
        print(f'{electrons_folder / result.subfolder} · radial cut found in {count} selection snapshots')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=square.PROJECT)
    parser.add_argument('--min-energy', type=float, default=combined.ENERGY_MIN,
                        help='Minimum kinetic energy in MeV for the charge and radial analysis.')
    gap_rule = parser.add_mutually_exclusive_group()
    gap_rule.add_argument('--gap-charge-percent', type=float, nargs='+', default=(0.1,),
                          help='Maximum gap charge as a percentage of the full-window charge (default 0.1).')
    gap_rule.add_argument('--empty-gap', action='store_true',
                          help='Require the older empty-gap selection.')
    args = parser.parse_args()
    try:
        percentages = () if args.empty_gap else args.gap_charge_percent
        run(args.project.expanduser().resolve(), args.min_energy, percentages)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
