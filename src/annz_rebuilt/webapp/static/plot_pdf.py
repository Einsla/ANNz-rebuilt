"""Draw the predicted PDF of any galaxy from a pdf_<time>.csv file.

A PDF here is a probability density function: a curve that is high where the
true value is likely. The file does not store the curve itself. It stores the
Gaussians (bell curves) that add up to it, three numbers each: weight, mean
and sigma. This script adds them up again and draws the result.

It works on its own, without ANNzPlus. It needs two packages:

    python -m pip install numpy matplotlib

Use it from a terminal, giving the file and one or more values of its first
column. That is source_row, the catalogue row (row 1 is the first galaxy under
the header), or the index column you chose in the Predict step, such as an ID:

    python plot_pdf.py pdf_20260101_120000.csv 12
    python plot_pdf.py pdf_20260101_120000.csv 12 40 57 --gaussians
    python plot_pdf.py pdf_20260101_120000.csv 12 --save galaxy12.png

or from your own Python code or notebook:

    from plot_pdf import read_galaxy, density, plot_galaxies
    plot_galaxies("pdf_20260101_120000.csv", [12, 40])
"""

import argparse
import csv

import numpy as np


def read_galaxy(path, row):
    """{target: (weights, means, sigmas)} of one galaxy.

    row is its value in the first column: a catalogue row or, if the file has
    an index column, its index. A repeated index gives the first galaxy.
    """
    with open(path, encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, [])
        targets = [c[: -len("_weight1")] for c in header[1:] if c.endswith("_weight1")]
        if not targets:
            raise ValueError(f"{path} is not a pdf_<time>.csv file.")
        for line in reader:
            if line and line[0] == str(row):
                # Per target: weight1, mean1, sigma1, weight2, mean2, ...
                numbers = np.array(line[1:], dtype=float).reshape(len(targets), -1, 3)
                return {
                    target: tuple(table.T) for target, table in zip(targets, numbers)
                }
    raise ValueError(
        f"{galaxy_name(path, row)} is not in this file: it is not in the catalogue, "
        "or was skipped because an input is missing."
    )


def galaxy_name(path, row):
    """How to name a galaxy in words: "Row 12", or its index, "objid 1237..."."""
    with open(path, encoding="utf-8-sig", newline="") as handle:
        name = next(csv.reader(handle))[0]
    return f"Row {row}" if name == "source_row" else f"{name} {row}"


def gaussians(x, weights, means, sigmas):
    """Height of every weighted Gaussian at every x: shape (Gaussians, x)."""
    z = (np.asarray(x, dtype=float) - means[:, None]) / sigmas[:, None]
    return weights[:, None] * np.exp(-0.5 * z**2) / (sigmas[:, None] * np.sqrt(2 * np.pi))


def density(x, weights, means, sigmas):
    """The PDF at every x: the sum of the weighted Gaussians."""
    return gaussians(x, weights, means, sigmas).sum(axis=0)


def plotting_range(weights, means, sigmas):
    """x values that cover 99.8% of the probability and every narrow peak."""
    x = np.unique(means[:, None] + sigmas[:, None] * np.linspace(-5, 5, 401))
    p = density(x, weights, means, sigmas)
    below = np.concatenate([[0], np.cumsum(np.diff(x) * (p[1:] + p[:-1]) / 2)])
    below /= below[-1]
    return x[(below > 0.001) & (below < 0.999)]


def plot_galaxies(path, rows, target=None, show_gaussians=False, save=None):
    """One graph per galaxy (and per target, unless one is named)."""
    import matplotlib.pyplot as plt

    graphs = []
    for row in rows:
        found = read_galaxy(path, row)
        if target is not None and target not in found:
            raise ValueError(f"Target {target!r} is not in {', '.join(found)}.")
        for name in [target] if target is not None else found:
            graphs.append((row, name, found[name]))
    figure, axes = plt.subplots(
        len(graphs), 1, figsize=(8, 3.6 * len(graphs)), squeeze=False
    )
    for axis, (row, name, mixture) in zip(axes[:, 0], graphs):
        x = plotting_range(*mixture)
        curve = density(x, *mixture)
        axis.fill_between(x, curve, color="#e6edfc")
        if show_gaussians:
            for number, part in enumerate(gaussians(x, *mixture)):
                label = "each Gaussian" if number == 0 else None
                axis.plot(x, part, color="#5d6677", linewidth=0.8, label=label)
        axis.plot(x, curve, color="#2f5fd0", linewidth=2, label="predicted PDF")
        mean = np.sum(mixture[0] * mixture[1])
        axis.axvline(mean, color="#1c2230", linestyle=":", label=f"mean {mean:.4g}")
        axis.set(title=galaxy_name(path, row), xlabel=name, ylabel="probability density")
        axis.set_ylim(bottom=0)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False)
    figure.tight_layout()
    if save:
        figure.savefig(save, dpi=200)
        print(f"Saved {save}")
    else:
        plt.show()
    return figure


def main(arguments=None):
    parser = argparse.ArgumentParser(description="Draw PDFs from a pdf_<time>.csv file.")
    parser.add_argument("file", help="the pdf_<time>.csv file")
    parser.add_argument("rows", nargs="+", help="catalogue rows, or values of the index column")
    parser.add_argument("--target", help="draw only this target")
    parser.add_argument(
        "--gaussians", action="store_true", help="also draw each Gaussian on its own"
    )
    parser.add_argument("--save", metavar="PICTURE", help="save a .png, .pdf or .svg file")
    options = parser.parse_args(arguments)
    try:
        plot_galaxies(
            options.file, options.rows, options.target, options.gaussians, options.save
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    except ModuleNotFoundError as error:
        parser.error(f"{error}. Run: python -m pip install numpy matplotlib")


if __name__ == "__main__":
    main()
