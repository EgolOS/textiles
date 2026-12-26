#!/usr/bin/env python3
"""Draw a program's benchmark progression as SVGs for its README.

Reads docs/progression/<author>/<program>.json and writes one SVG beside it for
each chart in the file, for example <program>-decode.svg and <program>-prefill.svg.
The files stay out of the program folder because the Arena index treats a
change there as a change to the measured program. See docs/progression/README.md
for the data format. Needs only the Python standard library.

  python3 tools/progression.py                      draw every program
  python3 tools/progression.py Quat3rnion/nemochonk draw one
      --embed      also add or refresh the images in the program README
      --png DIR    also write a PNG to DIR (needs rsvg-convert)
"""
import argparse
from contextlib import contextmanager
from datetime import date
from decimal import Decimal
from html import escape
import json
import math
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
WIDTH, HEIGHT = 1920, 1080
MARGIN, PLOT_LEFT, FIRST_X, RIGHT = 85, 132, 170, 1841
BASE_Y = 870  # bottom of the plot
METRIC_Y = 306  # baseline of the metric name above the plot
BACKGROUND, WHITE, MUTED, GRID = "#080e1f", "#f5f5ff", "#a3aed0", "#26324d"
GOLD, VIOLET = "#ffcb66", "#c4a7ff"
STAGE_COLORS = ("#4eecd8", "#ff85b8", "#7ab8ff", "#ff9e6b")
SANS = "Arial, 'Liberation Sans', Helvetica, sans-serif"
MONO = "Consolas, Menlo, 'DejaVu Sans Mono', 'Liberation Mono', monospace"
ANCHOR_END = ' text-anchor="end"'
START, END = "<!-- progression:start -->", "<!-- progression:end -->"

# Arial advance widths for ASCII 32-126, in 1/1000 em. Used to fit text.
REGULAR = [
    278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278, 556, 556, 556,
    556, 556, 556, 556, 556, 556, 556, 278, 278, 584, 584, 584, 556, 1015, 667, 667, 722, 722, 667,
    611, 778, 722, 278, 500, 667, 556, 833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667,
    667, 611, 278, 278, 278, 469, 556, 333, 556, 556, 500, 556, 556, 278, 556, 556, 222, 222, 500,
    222, 833, 556, 556, 556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500, 334, 260, 334, 584]
BOLD = [
    278, 333, 474, 556, 556, 889, 722, 238, 333, 333, 389, 584, 278, 333, 278, 278, 556, 556, 556,
    556, 556, 556, 556, 556, 556, 556, 333, 333, 584, 584, 584, 611, 975, 722, 722, 722, 722, 667,
    611, 778, 722, 278, 556, 722, 611, 833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667,
    667, 611, 333, 278, 333, 584, 556, 333, 556, 611, 556, 611, 556, 333, 611, 611, 278, 278, 556,
    278, 889, 611, 611, 611, 611, 389, 556, 333, 611, 556, 778, 556, 556, 500, 389, 280, 389, 584]


class DataError(ValueError):
    """The data file is wrong or does not fit on the graphic."""


def text_width(text, size, font="regular"):
    if font == "mono":
        return len(text) * size * 0.602
    table = BOLD if font == "bold" else REGULAR
    units = sum(table[ord(c) - 32] if 32 <= ord(c) < 127 else 600 if ord(c) < 0x2E80 else 1000
                for c in text)
    return units * size / 1000


def wrap(text, size, width, font="regular"):
    lines = []
    for word in text.split():
        if lines and text_width(f"{lines[-1]} {word}", size, font) <= width:
            lines[-1] += f" {word}"
        else:
            lines.append(word)
    return lines


def load(path):
    """Return {chart name: chart data}. Fields outside "charts" apply to every chart."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
    except json.JSONDecodeError as error:
        raise DataError(f"not valid JSON: {error}") from error
    if not isinstance(data, dict):
        raise DataError("must be a JSON object")
    charts = data.pop("charts", None)
    if not isinstance(charts, dict) or not charts:
        raise DataError('charts must hold at least one chart, such as "decode" or "prefill"')
    result = {}
    for name, chart in charts.items():
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", name):
            raise DataError(f'chart name "{name}" must be lowercase letters, digits and hyphens')
        if not isinstance(chart, dict):
            raise DataError(f"{name}: must be a JSON object")
        with chart_errors(name):
            result[name] = check({**data, **chart})
    return result


@contextmanager
def chart_errors(name):
    try:
        yield
    except DataError as error:
        raise DataError(f"{name}: {error}") from error


def check(data):
    for key in ("name", "metric", "unit"):
        if not isinstance(data.get(key), str) or not data[key]:
            raise DataError(f"{key} is required")
    milestones = data.get("milestones")
    if not isinstance(milestones, list) or len(milestones) < 2:
        raise DataError("milestones needs at least two entries")
    previous = date.min
    for number, item in enumerate(milestones, 1):
        where = f"milestone {number}"
        value = item.get("value")
        if isinstance(value, bool) or not isinstance(value, (int, Decimal)) or value < 0:
            raise DataError(f"{where}: value must be a number, 0 or more")
        try:
            item["day"] = date.fromisoformat(item["date"])
        except (KeyError, TypeError, ValueError) as error:
            raise DataError(f"{where}: date must be YYYY-MM-DD") from error
        if item["day"] < previous:
            raise DataError(f"{where}: milestones must be in date order")
        previous = item["day"]
        for entry in [item, *item.get("also", [])]:
            if not entry.get("label") or not entry.get("author"):
                raise DataError(f"{where}: author and label are required")
    goal = data.get("goal")
    if goal is not None and (isinstance(goal, bool) or not isinstance(goal, (int, Decimal)) or goal < 0):
        raise DataError("goal must be a number, 0 or more")
    return data


def date_range(first, last):
    def month_day(day):
        return f"{day:%b} {day.day}"
    if first == last:
        return f"{month_day(first)}, {first.year}"
    if first.year != last.year:
        return f"{month_day(first)}, {first.year} – {month_day(last)}, {last.year}"
    end = str(last.day) if first.month == last.month else month_day(last)
    return f"{month_day(first)}–{end}, {last.year}"


def credit(entry):
    return f"#{entry['pr']}  {entry['author']}" if entry.get("pr") else entry["author"]


def describe(data):
    """One sentence for screen readers and the README alt text."""
    first, last = data["milestones"][0], data["milestones"][-1]
    return (f"{data['name']} {data['metric'].lower()} went from {first['value']:,} to "
            f"{last['value']:,} {data['unit']}, {date_range(first['day'], last['day'])}.")


class Canvas:
    def __init__(self):
        self.shapes, self.texts, self.boxes = [], [], []

    def text(self, x, y, value, size, color=WHITE, font="regular", end=False):
        width = text_width(value, size, font)
        left = x - width if end else x
        self.boxes.append((left, y - size * 0.78, left + width, y + size * 0.24))
        style = {"regular": "s", "bold": "s b"}[font]
        self.texts.append(f'<text x="{x:.1f}" y="{y:.1f}" class="{style}" font-size="{size:g}" fill="{color}"'
                          f'{ANCHOR_END if end else ""}>{escape(value)}</text>')

    def mono(self, x, y, value, size, color, bold=False, end=False):
        # Fixed-width text needs its spaces kept, so they become no-break spaces.
        width = text_width(value, size, "mono")
        left = x - width if end else x
        self.boxes.append((left, y - size * 0.78, left + width, y + size * 0.24))
        self.texts.append(f'<text x="{x:.1f}" y="{y:.1f}" class="m{" b" if bold else ""}" font-size="{size:g}"'
                          f' fill="{color}"{ANCHOR_END if end else ""}>'
                          f'{escape(value).replace(" ", chr(160))}</text>')

    def line(self, x1, y1, x2, y2, color, width, extra=""):
        self.shapes.append(f'<path d="M{x1:.1f} {y1:.1f}L{x2:.1f} {y2:.1f}" stroke="{color}" '
                           f'stroke-width="{width}"{extra}/>')

    def rule(self, y, color, width, extra="", clear=3):
        """A line across the plot that stops for any text in its way."""
        x = PLOT_LEFT
        for left, top, right, bottom in sorted(self.boxes):
            if top - clear <= y <= bottom + clear and right > x and left < RIGHT:
                if left - 10 > x:
                    self.line(x, y, left - 10, y, color, width, extra)
                x = max(x, right + 10)
        if x < RIGHT:
            self.line(x, y, RIGHT, y, color, width, extra)


def plan_columns(milestones):
    """Choose column widths, a text scale and wrapped labels so that no column overlaps."""
    total = RIGHT - FIRST_X
    for scale, wrapped in ((1, False), (1, True), (0.9, True), (0.8, True), (0.7, True)):
        needs = []
        for index, item in enumerate(milestones):
            last = index == len(milestones) - 1
            widths = [text_width(f"{item['value']:,}", (66 if last else 46) * scale, "bold")]
            for entry in [item, *item.get("also", [])]:
                widths.append(text_width(credit(entry), 22 * scale, "mono"))
                parts = entry["label"].split() if wrapped else [entry["label"]]
                widths += [text_width(part, 24 * scale, "bold") for part in parts]
            needs.append(max(widths) + 32)
        if sum(needs) > total:
            continue
        # Give every column the same width, except those that need more.
        wide, share = set(), total / len(needs)
        while over := {i for i, need in enumerate(needs) if i not in wide and need > share}:
            wide |= over
            if len(wide) < len(needs):
                share = (total - sum(needs[i] for i in wide)) / (len(needs) - len(wide))
        columns = [needs[i] if i in wide else share for i in range(len(needs))]
        edges = [FIRST_X]
        for column in columns:
            edges.append(edges[-1] + column)
        return edges, scale
    raise DataError("too many milestones to fit; keep the most important ones")


def plan_axis(values, goal, heights, tops):
    """Return the value-to-y function and the tick values.

    heights: room each milestone needs under its line. tops: highest y it may use.
    """
    span = [*values] + ([goal] if goal is not None else [])
    high, low = max(span), min(span)
    if high == low:
        low = 0
    if high == 0:
        high = 1
    y_high = max(tops[i] for i, v in enumerate(values) if v == high) if high in values else 326
    y_low = BASE_Y - 20
    while True:
        slope = (y_low - y_high) / (high - low)
        ys = [y_high + (high - v) * slope for v in values]
        if all(y + height <= BASE_Y for y, height in zip(ys, heights)):
            break
        y_low -= 2
        if y_low <= y_high + 40:
            raise DataError("the text under the milestones is too tall; shorten labels or drop 'also' entries")
    y_high += max([0, *(top - y for y, top in zip(ys, tops))])
    slope = (y_low - y_high) / (high - low)
    bottom = low - (BASE_Y - y_low) / slope
    raw = (high - bottom) / 5
    power = 10 ** math.floor(math.log10(raw))
    step = next(m * power for m in (1, 2, 2.5, 5, 10) if m * power >= raw * 0.8)
    # Start the axis on a tick, unless that would need values below zero.
    if bottom >= 0:
        bottom = math.floor(bottom / step) * step
        slope = (BASE_Y - y_high) / (high - bottom)
    ticks = [n * step for n in range(max(0, math.ceil(bottom / step - 1e-9)), math.floor(high / step + 1e-9) + 2)]
    return (lambda v: y_high + (high - float(v)) * slope), ticks


def place_callout(canvas, callout, segments, near):
    """Put a callout in the free space closest to the point `near`."""
    width = callout.get("width", 440)
    title = wrap(callout["title"], 30, width, "bold")
    body = wrap(callout.get("text", ""), 25, width)
    box_width = max(text_width(line, size, font) for lines, size, font in ((title, 30, "bold"), (body, 25, "regular"))
                    for line in lines)
    box_height = 36 * len(title) + 34 * len(body) + 4
    gap = 24
    blocked = [(x1 - gap, y1 - gap, x2 + gap, y2 + gap) for x1, y1, x2, y2 in canvas.boxes + segments]
    best = None
    for y in range(METRIC_Y + 12, int(BASE_Y - box_height) - 8, 6):
        for x in range(PLOT_LEFT + 20, int(RIGHT - box_width) - 16, 6):
            if any(x < right and x + box_width > left and y < bottom and y + box_height > top
                   for left, top, right, bottom in blocked):
                continue
            distance = abs(x - near[0]) + min(abs(y - near[1]), abs(y + box_height - near[1]))
            if best is None or distance < best[0]:
                best = (distance, x, y)
    if best is None:
        raise DataError(f"no free space for the callout \"{callout['title']}\"; shorten or remove it")
    _, x, y = best
    y += 27
    for line in title:
        canvas.text(x, y, line, 30, font="bold")
        y += 36
    for line in body:
        canvas.text(x, y, line, 25, MUTED)
        y += 34


def fitted(value, size, width, font):
    """The largest font size, up to `size`, at which the text fits."""
    size = min(size, size * width / text_width(value, size, font))
    if size < 18:
        raise DataError(f'too long to fit: "{value}"')
    return math.floor(size * 10) / 10


def render(data):
    milestones = data["milestones"]
    count = len(milestones)
    values = [float(item["value"]) for item in milestones]
    goal = None if data.get("goal") is None else float(data["goal"])
    canvas = Canvas()
    span = RIGHT - MARGIN

    # Header.
    left = f"{data['name']}    /    {date_range(milestones[0]['day'], milestones[-1]['day'])}".upper()
    right = "    •    ".join(data.get("hardware", ["AMD Strix Halo", "gfx1151"])).upper()
    size = fitted(left + right + "    ", 24, span, "mono")
    canvas.mono(MARGIN, 72, left, size, STAGE_COLORS[0], bold=True)
    canvas.mono(RIGHT, 72, right, size, STAGE_COLORS[0], bold=True, end=True)
    title = data.get("title", f"{data['name']} progression")
    canvas.text(MARGIN - 4, 184, title, fitted(title, 92, span, "bold"), font="bold")
    if data.get("subtitle"):
        # The last value can reach up beside the subtitle, so keep clear of it.
        canvas.text(MARGIN, 246, data["subtitle"], fitted(data["subtitle"], 33, span - 250, "regular"), MUTED)
    metric = f"{data['metric']}  /  {data['unit']}".upper()
    canvas.mono(PLOT_LEFT + 22, METRIC_Y, metric, 20, MUTED, bold=True)
    metric_end = canvas.boxes[-1][2]

    # Text sizes and positions.
    edges, scale = plan_columns(milestones)
    blocks, heights, tops = [], [], []
    for index, item in enumerate(milestones):
        rows, y = [], 0
        room = edges[index + 1] - edges[index] - 29
        for number, entry in enumerate([item, *item.get("also", [])]):
            y += 62 * scale if number else 42 * scale
            rows.append((y, credit(entry), "credit", bool(number)))
            for line in wrap(entry["label"], 24 * scale, room, "bold"):
                y += 32 * scale
                rows.append((y, line, "label", bool(number)))
        blocks.append(rows)
        heights.append(y + 6)
        last = index == count - 1
        value_size = (66 if last else 46) * scale
        clear = edges[index] - 4 > metric_end + 20
        tops.append((316 if last else 340) if clear else METRIC_Y + 34 + value_size * 0.78)
    to_y, ticks = plan_axis(values, goal, heights, tops)
    ys = [to_y(value) for value in values]

    # Steps.
    colors, stage = [], 0
    for index, item in enumerate(milestones):
        if index and item.get("stage") != milestones[index - 1].get("stage"):
            stage += 1
        colors.append(GOLD if index == count - 1 else STAGE_COLORS[stage % len(STAGE_COLORS)])
    segments, gradients, fills, steps, dots = [], [], [], [], []
    for index, (y, color) in enumerate(zip(ys, colors)):
        x, end = edges[index], edges[index + 1]
        gradients.append(f'<linearGradient id="g{index}" x1="0" x2="0" y1="0" y2="1"><stop stop-color="{color}" '
                         f'stop-opacity=".2"/><stop offset="1" stop-color="{color}" stop-opacity="0"/></linearGradient>')
        fills.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{end - x:.1f}" height="{BASE_Y - y:.1f}" fill="url(#g{index})"/>')
        path = f"M{x:.1f} {y:.1f}H{end:.1f}"
        segments.append((x, y, end, y))
        if index:
            path = f"M{x:.1f} {ys[index - 1]:.1f}V{y:.1f}H{end:.1f}"
            segments.append((x, min(y, ys[index - 1]), x, max(y, ys[index - 1])))
        steps.append(f'<path d="{path}" stroke="{color}" stroke-width="7" fill="none" stroke-linejoin="round"/>')
        dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="20" fill="{color}" opacity=".16"/>'
                    f'<circle cx="{x:.1f}" cy="{y:.1f}" r="9" fill="{WHITE}" stroke="{color}" stroke-width="4"/>')

    # Text on the steps.
    for index, item in enumerate(milestones):
        x, y, color = edges[index], ys[index], colors[index]
        shown = f"{item['value']:,}"
        if index == count - 1:
            canvas.text(RIGHT, y - 22, shown, 66 * scale, color, "bold", end=True)
        else:
            from_above = index and ys[index - 1] < y
            canvas.text(x + (16 if from_above else -4), y - 22, shown, 46 * scale, color, "bold")
        for offset, line, kind, extra in blocks[index]:
            if kind == "credit":
                canvas.mono(x + 15, y + offset, line, 22 * scale, VIOLET if extra else color, bold=True)
            else:
                canvas.text(x + 15, y + offset, line, 24 * scale, font="bold")
        canvas.mono(x + 15, 909, f"{item['day']:%b} {item['day'].day}".upper(), 22 * scale, MUTED, bold=True)

    if goal is not None:
        segments.append((PLOT_LEFT, to_y(goal), RIGHT, to_y(goal)))
    for callout in data.get("callouts", []):
        index = count - 1
        if "near" in callout:
            index = next((i for i, item in enumerate(milestones) if item.get("pr") == callout["near"]), None)
            if index is None:
                raise DataError(f"callout near #{callout['near']}: no milestone has that pull request")
        place_callout(canvas, callout, segments, (edges[index], ys[index]))

    # Grid, drawn last so that it can stop for the text, but shown underneath.
    canvas.rule(BASE_Y, GRID, 2)
    for tick in ticks:
        y = to_y(tick)
        if y < METRIC_Y + 14 or goal is not None and abs(y - to_y(goal)) < 26:
            continue
        if y < BASE_Y - 1:
            canvas.rule(y, GRID, 2)
        canvas.mono(105, y + 7, f"{Decimal(f'{tick:.6g}').normalize():,f}", 22, MUTED, bold=True, end=True)
    if goal is not None:
        canvas.rule(to_y(goal), GOLD, 2, ' stroke-dasharray="14 11" opacity=".65"', clear=9)
        canvas.mono(105, to_y(goal) + 7, f"{data['goal']:,}", 22, GOLD, bold=True, end=True)

    # Footer.
    footer = data.get("footer", [])
    if len(footer) > 2:
        raise DataError("footer holds at most two lines")
    if footer:
        canvas.line(MARGIN, 958, RIGHT, 958, GRID, 2)
        canvas.text(MARGIN, 1001, footer[0], fitted(footer[0], 24, span, "regular"), MUTED)
    if len(footer) == 2:
        canvas.mono(MARGIN, 1040, footer[1], fitted(footer[1], 21, span, "mono"), MUTED)

    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-labelledby="t d">',
        f"<title id=\"t\">{escape(title)}</title>", f"<desc id=\"d\">{escape(describe(data))}</desc>",
        f"<style>.s{{font-family:{SANS}}}.m{{font-family:{MONO}}}.b{{font-weight:700}}</style>",
        "<defs>", *gradients, "</defs>",
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="{BACKGROUND}"/>',
        *fills, *canvas.shapes, *steps, *dots, *canvas.texts, "</svg>", ""])


def embed(readme, charts, svgs):
    """Add the images under the README heading, or replace the ones already there."""
    images = []
    for name, data in charts.items():
        alt = describe(data).replace("[", "(").replace("]", ")")
        images.append(f"![{alt}]({'../' * 3}{svgs[name].relative_to(readme.parents[3]).as_posix()})")
    block = "\n\n".join(images)
    block = f"{START}\n{block}\n{END}"
    text = readme.read_text(encoding="utf-8")
    if START in text and END in text:
        before, rest = text.split(START, 1)
        text = before + block + rest.split(END, 1)[1]
    else:
        heading = re.search(r"^# .*\n", text, re.M)
        at = heading.end() if heading else 0
        text = f"{text[:at]}\n{block}\n\n{text[at:].lstrip(chr(10))}"
    readme.write_text(text, encoding="utf-8")


def main(argv=None, root=ROOT):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("programs", nargs="*", metavar="author/program")
    parser.add_argument("--embed", action="store_true", help="add or refresh the images in the program README")
    parser.add_argument("--png", type=Path, metavar="DIR", help="also write PNG files (needs rsvg-convert)")
    args = parser.parse_args(argv)
    folder = root / "docs/progression"
    paths = [folder / f"{program}.json" for program in args.programs] or sorted(folder.glob("*/*.json"))
    failed = False
    for path in paths:
        program = path.relative_to(folder).with_suffix("").as_posix()
        try:
            charts, svgs, drawings = load(path), {}, {}
            for name, data in charts.items():
                with chart_errors(name):
                    drawings[name] = render(data)
            for name, drawing in drawings.items():
                svg = svgs[name] = path.with_name(f"{path.stem}-{name}.svg")
                svg.write_text(drawing, encoding="utf-8")
                print(svg.relative_to(root))
                if args.png:
                    args.png.mkdir(parents=True, exist_ok=True)
                    target = args.png / f"{program.replace('/', '-')}-{name}.png"
                    subprocess.run(["rsvg-convert", "-w", str(WIDTH), "-o", str(target), str(svg)], check=True)
                    print(target)
            if args.embed:
                readme = root / "programs" / program / "README.md"
                embed(readme, charts, svgs)
                print(readme.relative_to(root))
        except (DataError, OSError, subprocess.CalledProcessError) as error:
            print(f"progression: {program}: {error}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
