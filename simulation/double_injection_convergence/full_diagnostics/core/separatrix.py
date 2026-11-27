"""Frozen separatrices. The model and contour solver follow the R8 analysis."""

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import brentq, minimize_scalar
from scipy.signal import find_peaks
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .fields import MC2_MEV, XI_LABEL, shared_xi_limits

COLOURS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00")
BLUE, GREEN, PURPLE = "#3d6f8c", "#29826c", "#9b76b3"


def potential(x, ez):
    # Same m=0 field, integration sign, units and gauge as the existing R8 code.
    psi = -1e-3 / MC2_MEV * cumulative_trapezoid(ez, x, initial=0)
    return psi - np.interp(0, x, psi)


def kinetic(u, q, beta):
    u = np.asarray(u)
    gamma = np.sqrt(q + u * u)
    return np.where(u >= 0, q / (gamma + np.abs(u)) + (1 - beta) * u, gamma - beta * u)


def branches(x, level, model):
    q, beta = model["q2"](x), model["beta"]
    a = level + model["psi"](x)
    delta = (1 - beta) * (1 + beta)
    gap = a - np.sqrt(q * delta)
    valid = (a > 0) & (gap >= -2e-9)
    root = np.sqrt(np.maximum(gap, 0) * (a + np.sqrt(q * delta)).clip(min=0))
    den = beta * a + root
    low = np.full(np.shape(a), np.nan)
    np.divide(q - a * a, den, out=low, where=valid & (den != 0))
    high = np.where(valid, den / delta, np.nan)
    if np.any(valid):
        residual = max(
            float(
                np.max(np.abs(kinetic(low[valid], q[valid], beta) - model["psi"](x[valid]) - level))
            ),
            float(
                np.max(
                    np.abs(kinetic(high[valid], q[valid], beta) - model["psi"](x[valid]) - level)
                )
            ),
        )
        if residual > 1e-8:
            raise ValueError(f"Contour Hamiltonian residual too large: {residual:g}")
    else:
        residual = 0.0
    return low, high, residual


def extremum(g, left, right, maximum):
    sign = -1 if maximum else 1
    fit = minimize_scalar(
        lambda x: sign * float(g(x)),
        bounds=(left, right),
        method="bounded",
        options={"xatol": 1e-12},
    )
    return float(fit.x)


def turn(g, centre, end, level):
    xs = np.linspace(centre, end, 15001)
    vals = g(xs) - level
    hits = np.flatnonzero(vals >= 0)
    if len(hits):
        j = int(hits[0])
        if j == 0:
            raise ValueError("Limiting level does not enclose the well centre.")
        return float(brentq(lambda x: float(g(x) - level), *sorted([xs[j - 1], xs[j]]), xtol=1e-12))
    if abs(float(g(end) - level)) < 2e-9:
        return float(end)
    raise ValueError("Unresolved turning point: refusing to invent closure.")


def make_model(x, psi_values, a2_values, beta, bounds, require_front=True):
    if not 0 < beta < 1:
        raise ValueError("Reference beta must be subluminal.")
    if not np.all(np.isfinite(np.r_[x, psi_values, a2_values, bounds])):
        raise ValueError("Non-finite profile or first-bucket geometry.")
    psi = CubicSpline(x, psi_values, extrapolate=False)
    q2 = PchipInterpolator(x, 1 + np.maximum(a2_values, 0), extrapolate=False)
    delta = (1 - beta) * (1 + beta)
    g = lambda xx: np.sqrt(q2(xx) * delta) - psi(xx)
    model = dict(x=x, psi=psi, q2=q2, beta=float(beta), g=g)
    # The old first-period interval brackets the rear saddle between two wells.
    xx = np.linspace(bounds[0], bounds[1], 12001)
    j = int(np.argmax(g(xx)))
    if j in (0, len(xx) - 1):
        raise ValueError("No resolved interior rear saddle.")
    rear = extremum(g, xx[j - 1], xx[j + 1], True)
    model.update(rear=rear, hr=float(g(rear)))
    # The first-bucket well lies in front of the rear saddle, near the front
    # field-period boundary. The optical ponderomotive term matters near laser.
    xx = np.linspace(rear + 0.05, min(2.0, x[-1] - 0.1), 20001)
    minima, _ = find_peaks(-g(xx), prominence=1e-7)
    if not len(minima):
        raise ValueError("No resolved first-bucket well centre.")
    nearby = minima[abs(xx[minima] - bounds[1]) <= 4.0]
    if not len(nearby):
        raise ValueError("No well centre near the established first-bucket boundary.")
    # Choose the actual well bottom, not a tiny ripple nearest a smoothed root.
    j = int(nearby[np.argmin(g(xx[nearby]))])
    centre = extremum(g, xx[j - 1], xx[j + 1], False)
    model["centre"] = centre
    xx = np.linspace(centre + 0.01, x[-1] - 0.1, 30001)
    peaks, props = find_peaks(g(xx), prominence=1e-7)
    if not len(peaks):
        if require_front:
            raise ValueError("No resolved forward saddle. No closed region was drawn.")
        model.update(front=None, closed=False)
        return model
    k = int(np.argmax(g(xx[peaks])))
    j = int(peaks[k])
    front = extremum(g, xx[j - 1], xx[j + 1], True)
    hf = float(g(front))
    level = min(model["hr"], hf)
    left = turn(g, centre, rear, level)
    right = turn(g, centre, front, level)
    phase = 0.5 * (left + right) - 0.5 * (right - left) * np.cos(np.linspace(0, np.pi, 5001))
    low, high, residual = branches(phase, level, model)
    if not np.all(np.isfinite(np.r_[low, high])):
        raise ValueError("Forbidden interval inside candidate island.")
    for point, ii in [(left, 0), (right, -1)]:
        if abs(float(g(point)) - level) > 2e-8:
            raise ValueError("Endpoint is not a verified turning point.")
        low[ii] = high[ii] = beta * np.sqrt(q2(point) / delta)
    model.update(
        front=front,
        hf=hf,
        level=level,
        left=left,
        right=right,
        phase=phase,
        low=low,
        high=high,
        residual=residual,
        prominence=float(props["prominences"][k]),
        closed=True,
    )
    return model


def contours(frame):
    if frame.bucket is None:
        return {}, frame.bucket_status
    try:
        model = make_model(
            frame.xi,
            potential(frame.xi, frame.ez_axis),
            frame.a2,
            frame.beta,
            frame.bucket,
            require_front=False,
        )
        x = np.unique(
            np.r_[
                np.linspace(frame.xi[0], frame.xi[-1], 16001),
                model["rear"],
                model["front"] if model["closed"] else [],
            ]
        )
        curves = {}
        for boundary, level in (("rear", "hr"), ("front", "hf")):
            if model.get(boundary) is not None:
                low, high, residual = branches(x, model[level], model)
                curves[boundary] = (low, high, residual)
    except ValueError as error:
        return {}, str(error)
    model.update(x_plot=x, curves=curves)
    return model, "closed" if model["closed"] else "Forward saddle unresolved"


def draw_panel(ax, frame, model, status, markers, label, *, xlim=None):
    handles = []
    if model.get("closed"):
        ax.fill_between(model["phase"], model["low"], model["high"], color=PURPLE, alpha=0.18, lw=0)
    for key, color, title in (
        ("rear", BLUE, "Rear separatrix"),
        ("front", GREEN, "Forward separatrix"),
    ):
        if key in model.get("curves", {}):
            low, high, _ = model["curves"][key]
            ax.plot(model["x_plot"], low, color=color, lw=1.9)
            ax.plot(model["x_plot"], high, color=color, lw=1.9)
            handles.append(Line2D([], [], color=color, lw=1.9, label=title))
    if model.get("closed"):
        color = GREEN if model["hf"] < model["hr"] else BLUE
        ax.plot(model["phase"], model["low"], color=color, lw=1.9)
        ax.plot(model["phase"], model["high"], color=color, lw=1.9)
        handles.append(Patch(facecolor=PURPLE, alpha=0.18, label="Frozen-model trapped region"))

    for rank, (particle_id, xi, uz, row) in enumerate(markers, 1):
        tag = f"ID {particle_id}" if particle_id is not None else f"row {row}"
        artist = ax.scatter(
            xi,
            uz,
            marker="o",
            s=62,
            color=COLOURS[rank - 1],
            edgecolor="white",
            linewidth=0.7,
            zorder=12 - rank,
            label=f"{rank} · {tag}",
        )
        handles.append(artist)
    note = f"Reference model  ·  r = 0, u⊥ = 0\nβ_ref = {frame.beta:.7f}"
    note += f"\n{len(markers)} foremost eligible electrons"
    if status != "closed":
        note += "\nClosed region unresolved"
    ax.text(
        0.02,
        0.97,
        note,
        transform=ax.transAxes,
        va="top",
        fontsize=10,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.9),
        zorder=8,
    )
    if handles:
        ax.legend(handles=handles, loc="lower right", framealpha=0.94, edgecolor="none", fontsize=9)
    if xlim is None:
        xlim = max(frame.xi[0], -45), min(frame.xi[-1], 15)
    ax.set(
        xlabel=XI_LABEL,
        ylabel=r"Longitudinal momentum $u_z=p_z/(m_e c)$",
        title=frame.title(label),
        xlim=xlim,
    )
    ax.set_yscale("symlog", linthresh=1.0, linscale=0.8)
    # The most energetic branches can be large. Set the range from the
    # displayed coordinates, and include the zero and all overlay particles.
    finite = [-1.0, 160.0, *[point[2] for point in markers]]
    if model:
        left, right = ax.get_xlim()
        visible = (model["x_plot"] >= left) & (model["x_plot"] <= right)
        for low, high, _ in model["curves"].values():
            finite.extend(low[visible & np.isfinite(low)])
            finite.extend(high[visible & np.isfinite(high)])
    ax.set_ylim(min(finite) * 1.15, max(finite) * 1.15)
    ax.axhline(0, color=".65", lw=0.65)
    ax.grid(alpha=0.16)


def draw(panels, path, title=None, *, common_range=False):
    count = len(panels)
    width = 10.8 if count == 1 else max(14, 5.8 * count)
    fig, axes = plt.subplots(1, count, figsize=(width, 6.5), squeeze=False, layout="constrained")
    axes = axes[0]
    xlim = shared_xi_limits(frame for frame, *_ in panels) if common_range else None
    for ax, panel in zip(axes, panels):
        draw_panel(ax, *panel, xlim=xlim)
    if count > 1:
        for getter, setter in (("get_xlim", "set_xlim"), ("get_ylim", "set_ylim")):
            bounds = [getattr(ax, getter)() for ax in axes]
            limits = min(x[0] for x in bounds), max(x[1] for x in bounds)
            for ax in axes:
                getattr(ax, setter)(*limits)
        axes[-1].set_ylabel("")
    if title:
        fig.suptitle(title)
    fig.savefig(path, dpi=210)
    plt.close(fig)
