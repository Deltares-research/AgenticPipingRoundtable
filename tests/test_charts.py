from __future__ import annotations

import base64

import pytest

from agentic_piping.charts import ChartError, make_chart

DATA = {"distributions": [{"p5": 0.02, "p50": 0.05, "p95": 0.19}], "values": {}}
GOOD = (
    "d = data['distributions'][0]\n"
    "fig, ax = plt.subplots()\n"
    "ax.bar(['P5', 'P50', 'P95'], [d['p5'], d['p50'], d['p95']])\n"
    "ax.set_ylabel('Hc/L [-]')\n"
)


def test_valid_code_renders_png() -> None:
    chart = make_chart("t", "c", GOOD, DATA)
    assert base64.b64decode(chart.png_base64).startswith(b"\x89PNG")


@pytest.mark.parametrize(
    "code",
    [
        "import os\nplt.subplots()",
        "open('x.txt', 'w')\nplt.subplots()",
        "plt.subplots()\nplt.savefig('x.png')",
        "x = ().__class__.__bases__\nplt.subplots()",
        "x = '{0.__class__}'.format(1)\nplt.subplots()",
    ],
)
def test_unsafe_code_is_rejected(code: str) -> None:
    with pytest.raises(ChartError):
        make_chart("t", "c", code, DATA)


def test_runtime_errors_are_reported_to_the_model() -> None:
    with pytest.raises(ChartError, match="KeyError"):
        make_chart("t", "c", "plt.subplots()\ndata['missing']", DATA)


def test_code_without_figure_is_rejected() -> None:
    with pytest.raises(ChartError, match="figure"):
        make_chart("t", "c", "x = 1", DATA)
