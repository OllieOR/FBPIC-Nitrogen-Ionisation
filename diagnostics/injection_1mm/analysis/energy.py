"""Energy-cut comparisons inside the same leading window."""

from .figures import save

import matplotlib.pyplot as plt


def plot_high_energy(series, destination, shade):
    panels = (
        (100, series),
        (50, [entry for entry in series if entry[2] == "N2"]),
    )
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.8), sharex=True, layout="constrained")
    for row, (threshold, populations) in zip(axes, panels, strict=True):
        for name, run, origin, (colour, linestyle) in populations:
            table = run.scope(origin, threshold=threshold)
            distance = table.distance_from_entrance_um
            mean_energy = table.mean_K_MeV.where(table.effective_macroparticles >= 20)
            for ax, values in zip(row, (table.charge_pC, mean_energy), strict=True):
                ax.plot(distance, values, label=name, color=colour, linestyle=linestyle)
        for ax, metric in zip(row, ("Charge (pC)", "Mean K (MeV)"), strict=True):
            shade(ax)
            ax.set_ylabel(metric)
        row[0].set_title(f"Leading charge, K ≥ {threshold} MeV")
        row[1].set_title(f"Mean energy, K ≥ {threshold} MeV")
        row[0].legend(frameon=False, fontsize=8, ncol=2)
    for ax in axes[-1]:
        ax.set_xlabel("Laser distance from plasma entrance (µm)")
    save(fig, destination / "10_High_energy.png")
