"""Checks on the paper's figures and tables drawn from the committed reference run.

Purpose: protect what the reader of the journal paper sees in the Gamma forecast figures,
the two-hypotheses figure of the worked day, and the wording of every figure and table.

Inputs: the committed results under publication/2_journal_article/results/ (read through
the paper package), and the paper package itself (``manuscript``, ``figures``, ``tables``,
``results``).

Outputs: none; figures are built in memory and closed after use.

Key steps:
1. The saved Gamma forecasts reproduce the published one-week-ahead RMSE per model.
2. The manuscript figure registry carries the forecast figures under their numbers.
3. Figure 5 shows the sign-kept and sign-flipped hypotheses in two panels, with the
   underlying load computed from the recorded net load and the solar generation estimate.
4. Figure 12 shows one forecast week per data condition, every model against the reviewed
   reference.
5. No figure or table text uses a replaced word ("raw", "demand", "manual", ...).

Each figure is built once per module through a module-scoped fixture.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.text import Text  # noqa: E402

ARTICLE = Path(__file__).resolve().parents[1] / "publication" / "2_journal_article"
sys.path.insert(0, str(ARTICLE))

from paper import config, figures, manuscript, results, tables  # noqa: E402

SLOTS = 96                                              # fifteen-minute slots in a day
MODELS = ("seasonal_naive", "linear_regression", "xgboost")
PUBLISHED_RMSE = {                                      # MW, as printed in the paper
    "raw_uncorrected": (4.81, 4.72, 4.42),
    "m9_corrected": (3.61, 3.12, 2.72),
}
REPLACED_WORDS = re.compile(r"net demand|\bdemand\b|\braw\b|\bmanual\b|\bmanually\b|solar estimate|reviewers",
                            re.IGNORECASE)
# Table I's label-source cell names the review activity itself, not a data series, so "Manual" stays.
ALLOWED = ["Manual review of every site-day: span to flip and confidence, sure or unsure"]


@pytest.fixture(scope="module")
def settings() -> config.Settings:
    return config.load(check_hashes=False)


# ----------------------------------------------------------------------------- helpers

def data_lines(axis) -> list:
    """Labelled lines of a full series: drops reference lines (two points) and unlabelled ones."""
    return [line for line in axis.get_lines()
            if len(line.get_xdata()) > 2 and not line.get_label().startswith("_")]


def line_starting(axis, prefix: str):
    """The one 96-point line of ``axis`` whose legend label starts with ``prefix``."""
    found = [line for line in axis.get_lines()
             if len(line.get_xdata()) == SLOTS and line.get_label().startswith(prefix)]
    assert len(found) == 1, f"expected one line labelled '{prefix}...', got {[x.get_label() for x in found]}"
    return found[0]


def figure_texts(figure) -> list[str]:
    return [t.get_text() for t in figure.findobj(Text) if t.get_text()]


def table_texts(frame: pd.DataFrame) -> list[str]:
    cells = [v for column in frame.columns for v in frame[column].tolist() if isinstance(v, str)]
    return [str(c) for c in frame.columns] + cells


# ----------------------------------------------------------------------------- 1. Gamma forecasts

def test_saved_forecasts_reproduce_published_rmse(settings):
    predictions = results.gamma_predictions(settings)
    for condition, expected in PUBLISHED_RMSE.items():
        for model, rmse in zip(MODELS, expected, strict=True):
            rows = predictions[(predictions["data_condition"] == condition) & (predictions["model"] == model)]
            rows = rows.dropna(subset=["y_pred", "y_reference"])
            assert len(rows), f"no predictions for {condition}, {model}"
            got = float(np.sqrt(((rows["y_pred"] - rows["y_reference"]) ** 2).mean()))
            assert round(got, 2) == rmse, f"{condition}, {model}: RMSE {got:.4f} MW, published {rmse} MW"


# ----------------------------------------------------------------------------- 2. figure registry

def test_figure_registry_numbers():
    names = manuscript.FIGURES
    for name in ("fig11_forecast_week", "fig12_forecast_example", "fig13_forecast_rmse"):
        assert name in names, f"{name} missing from manuscript.FIGURES"
    assert "fig12_forecast_rmse" not in names
    assert len(names) == 13


# ----------------------------------------------------------------------------- 3. figure 5, the two hypotheses

@pytest.fixture(scope="module")
def fig05(settings):
    figure = manuscript.fig05_two_hypotheses(settings)
    yield figure
    plt.close(figure)


@pytest.fixture(scope="module")
def worked_day(settings):
    y, s, _, _, best = manuscript.worked_day_evidence(settings)
    return np.asarray(y, float), np.asarray(s, float), np.asarray(best.mask(SLOTS), bool)


def test_fig05_has_kept_and_flipped_panels(fig05, worked_day):
    y, s, inside = worked_day
    axes = fig05.axes
    assert len(axes) == 2, f"expected two panels, got {len(axes)}"
    kept_axis, flipped_axis = axes
    assert kept_axis.get_position().y0 > flipped_axis.get_position().y0, "(a) sign kept must sit above (b)"

    for axis in axes:
        assert len([x for x in axis.get_lines() if len(x.get_xdata()) == SLOTS]) == 3

    # (a) sign kept: the recorded net load, and underlying load s + y.
    np.testing.assert_allclose(line_starting(kept_axis, "net load").get_ydata(), y)
    np.testing.assert_allclose(line_starting(kept_axis, "underlying load").get_ydata(), s + y)

    # (b) sign flipped inside W only.
    net_flipped = np.asarray(line_starting(flipped_axis, "net load").get_ydata(), float)
    np.testing.assert_allclose(net_flipped, np.where(inside, -y, y))
    assert (net_flipped[inside] < 0).any(), "flipped net load never goes below zero inside W"
    np.testing.assert_allclose(line_starting(flipped_axis, "underlying load").get_ydata(),
                               np.where(inside, s - y, s + y))

    # The underlying load is the line to read: thicker than the others, a different colour per panel.
    for axis in axes:
        underlying = line_starting(axis, "underlying load").get_linewidth()
        assert underlying > line_starting(axis, "net load").get_linewidth()
        assert underlying > line_starting(axis, "solar generation estimate").get_linewidth()
    colours = [to_rgba(line_starting(axis, "underlying load").get_color()) for axis in axes]
    assert colours[0] != colours[1], "the two underlying-load lines share a colour"

    assert not [t for t in figure_texts(fig05) if "reviewed span" in t]


# ----------------------------------------------------------------------------- 4. figure 12, a forecast week

@pytest.fixture(scope="module")
def fig12(settings):
    figure = manuscript.FIGURES["fig12_forecast_example"](settings)
    yield figure
    plt.close(figure)


def test_fig12_forecast_example_has_two_panels(fig12):
    axes = fig12.axes
    assert len(axes) == 2, f"expected two panels, got {len(axes)}"
    assert "uncorrected" in axes[0].get_title(loc="left").lower()
    assert "m9_pbm-corrected" in axes[1].get_title(loc="left").lower()

    expected = {"reviewed reference", *(manuscript.PAPER_MODEL_LABELS[m] for m in MODELS)}
    for axis in axes:
        lines = data_lines(axis)
        labels = [line.get_label() for line in lines]
        assert len(lines) == 4 and set(labels) == expected, f"{axis.get_title(loc='left')}: {labels}"
        reference = lines[labels.index("reviewed reference")]
        assert len(reference.get_xdata()) == 7 * SLOTS
        steps = np.diff(axis.get_yticks())
        np.testing.assert_allclose(steps, 4.0, err_msg="y major ticks must be 4 MW apart")


# ----------------------------------------------------------------------------- 5. wording

@pytest.fixture(scope="module")
def displayed_texts(settings) -> list[tuple[str, str]]:
    """``(name, text)`` for every text shown in every figure and table of the paper and its supplement."""
    texts: list[tuple[str, str]] = []
    for name, draw in {**figures.FIGURES, **figures.SUPPLEMENTARY}.items():
        figure = draw(settings)
        texts += [(name, t) for t in figure_texts(figure)]
        plt.close(figure)
    for name, build in {**tables.TABLES, **tables.SUPPLEMENTARY}.items():
        texts += [(name, t) for t in table_texts(build(settings))]
    return texts


def test_no_replaced_words_in_figures_and_tables(displayed_texts):
    offending = [(name, text) for name, text in displayed_texts
                 if text not in ALLOWED and REPLACED_WORDS.search(text)]
    assert not offending, "replaced words still shown:\n" + "\n".join(f"{n}: {t!r}" for n, t in offending)
