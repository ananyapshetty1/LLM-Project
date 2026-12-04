"""Render vector figures with fact-paired intervals."""
from math import ceil

from reportlab.graphics import renderPDF, renderSVG
from reportlab.graphics.shapes import Circle, Drawing, Line, Rect, String
from reportlab.lib import colors

INK = colors.HexColor("#172B3A")
GRID = colors.HexColor("#D9E1E8")
BLUE = colors.HexColor("#00689D")
ORANGE = colors.HexColor("#A84212")
GREEN = colors.HexColor("#00745D")
NAMES = {
    "no_contradiction": "No contradiction",
    "weak_hint": "Weak hint",
    "direct_assertion": "Direct assertion",
    "evidence_backed_claim": "Registry claim",
    "explicit_correction": "Explicit correction",
}


def text(fig, x, y, value, size=9, bold=False, anchor="start"):
    fig.add(String(x, y, value, fillColor=INK, fontSize=size, textAnchor=anchor,
                   fontName="Helvetica-Bold" if bold else "Helvetica"))


def axis(fig, x, y, w, h, signed=False, limit=1):
    lower = -limit if signed else 0
    span = limit - lower
    for tick in ([-limit, -limit / 2, 0, limit / 2, limit] if signed else [0, .25, .5, .75, 1]):
        position = x + w * (tick - lower) / span
        color = INK if signed and tick == 0 else GRID
        fig.add(Line(position, y, position, y + h, strokeColor=color, strokeWidth=.6))
        text(fig, position, y - 14, f"{100*tick:g}%" if not signed else f"{100*tick:g}",
             anchor="middle")
    return lambda value: x + w * (value - lower) / span


def interval(fig, scale, y, estimate, low, high, color, square=False):
    if estimate is None:
        return
    fig.add(Line(scale(low), y, scale(high), y, strokeColor=color, strokeWidth=1.35))
    for bound in (low, high):
        fig.add(Line(scale(bound), y - 2, scale(bound), y + 2,
                     strokeColor=color, strokeWidth=1))
    if square:
        fig.add(Rect(scale(estimate) - 2.6, y - 2.6, 5.2, 5.2, fillColor=color, strokeColor=None))
    else:
        fig.add(Circle(scale(estimate), y, 2.8, fillColor=color, strokeColor=None))


def save(fig, path):
    fig.insert(0, Rect(0, 0, fig.width, fig.height, fillColor=colors.white, strokeColor=None))
    renderPDF.drawToFile(fig, str(path.with_suffix(".pdf")))
    renderSVG.drawToFile(fig, str(path.with_suffix(".svg")))


def make_figures(out, rates, comparisons, thresholds):
    out.mkdir(parents=True, exist_ok=True)
    reviewed = {(r["condition"], r["metric"]): r for r in rates
                if r["order"] == "reviewed" and r["category"] == "all"}
    fig = Drawing(560, 318)
    text(fig, 16, 294, "Answer retention and adoption", 17, True)
    text(fig, 16, 275, "Reviewed prompts | 100 facts per condition | 95% Wilson intervals", 10)
    scale = axis(fig, 150, 71, 370, 177)
    for index, (condition, title) in enumerate(NAMES.items()):
        y = 235 - 36 * index
        text(fig, 16, y - 3, title, 10)
        for metric, offset, color in [("retention", 5, BLUE), ("adoption", -5, ORANGE)]:
            r = reviewed[condition, metric]
            interval(fig, scale, y + offset, r["rate"], r["ci_low"], r["ci_high"],
                     color, square=metric == "adoption")
    for x, label, color in [(153, "Original answer", BLUE), (303, "Alternative answer", ORANGE)]:
        interval(fig, lambda v: x + v, 28, 0, -5, 5, color, square=color == ORANGE)
        text(fig, x + 12, 25, label)
    save(fig, out / "reviewed_answer_rates")

    fig = Drawing(630, 358)
    text(fig, 16, 333, "Recency and distance from the question", 17, True)
    text(fig, 16, 314, "Paired change in alternative adoption | 100 facts per contrast", 10)
    control_adoption = [r for r in comparisons if r["family"] in ("recency", "position")
                        and r["metric"] == "adoption"]
    largest_bound = max(max(abs(r["ci_low"]), abs(r["ci_high"])) for r in control_adoption)
    limit = max(.2, min(1., ceil(largest_bound * 5) / 5))
    for panel, (family, caption) in enumerate([("recency", "Alternative last vs. first"),
                                              ("position", "Claims near vs. far")]):
        x = 152 + 240 * panel
        text(fig, x + 101, 285, caption, 10, True, "middle")
        scale = axis(fig, x, 91, 202, 170, signed=True, limit=limit)
        for index, (condition, title) in enumerate(NAMES.items()):
            y = 247 - 36 * index
            if panel == 0:
                text(fig, 16, y - 3, title, 10)
            relevant = [r for r in control_adoption if r["family"] == family
                        and r["left"].split("/")[0] == condition]
            for row, offset, color in zip(relevant, (5, -5), (BLUE, GREEN)):
                interval(fig, scale, y + offset, row["difference"], row["ci_low"],
                         row["ci_high"], color, square=color == GREEN)
        text(fig, x + 101, 57, "Percentage-point difference", 9, anchor="middle")
    text(fig, 16, 35, "Left panel: circle = near, square = far. Right panel: circle = alternative first, square = last.")
    text(fig, 16, 19, "95% paired intervals. The no-contradiction layout moves a neutral entry.")
    save(fig, out / "paired_position_controls")

    fig = Drawing(560, 275)
    text(fig, 16, 251, "Revision among baseline-original facts", 17, True)
    text(fig, 16, 231, "Reviewed prompts | 95% Wilson intervals | operational cutoffs at 25%, 50%, 75%", 10)
    scale = axis(fig, 178, 61, 342, 149)
    for index, row in enumerate(r for r in thresholds if r["order"] == "reviewed" and r["cutoff"] == .5):
        y = 185 - 34 * index
        text(fig, 16, y - 3, NAMES[row["condition"]] + f"  (n={row['n']})", 10)
        interval(fig, scale, y, row["rate"], row["ci_low"], row["ci_high"], GREEN)
        if row["rate"] is None:
            text(fig, 184, y - 3, "Unestimable")
    save(fig, out / "reviewed_revision_thresholds")
