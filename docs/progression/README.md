# Progression graphics

`tools/progression.py` draws the benchmark history of a program as SVG
charts, for example one for decode and one for prefill. It needs only Python 3.11 or later. Each program has one data file here:

```
docs/progression/<author>/<program>.json           you write this
docs/progression/<author>/<program>-<chart>.svg    the script writes one for each chart
```

The chart design is by [@jaberrio](https://github.com/jaberrio).

Keep these files out of the program folder. A change in that folder makes the
measured speeds in the Arena index out of date.

```bash
python3 tools/progression.py                                # draw every program
python3 tools/progression.py Quat3rnion/nemochonk           # draw one program
python3 tools/progression.py Quat3rnion/nemochonk --embed   # also put the charts in the program README
python3 tools/progression.py --png /some/folder             # also write PNG files (needs rsvg-convert)
```

`--embed` puts the images below the first heading. If you run it again, it
replaces only the text between the `progression:start` and `progression:end`
comments.

## Add a milestone

[CONTRIBUTING](../../CONTRIBUTING.md#progression-charts) says when a pull request
must add a milestone. Append it to the chart's `milestones`:

```json
{"value": 320.5, "date": "2026-12-30", "pr": 40, "author": "alice", "label": "Faster verify", "stage": "16 sessions"}
```

A chart has space for about nine milestones. If the script reports that there are
too many, remove the ones with the smallest gains. Keep the first and the last.

## Automatic updates

You only have to change the `.json` file. The `check` workflow reports bad data
on the pull request. After the merge to `main`, the `progression` workflow draws
the charts, puts them in the program README and commits the result. The program
must have a `README.md`.

If you rename or remove a chart, delete its old `.svg` file. If you delete a
data file, also remove the chart block from the program README.

## Data

Copy [nemochonk.json](Quat3rnion/nemochonk.json) to start. `charts` holds
one entry for each chart. Its key, such as `decode` or `prefill`, goes in the
file name. Fields outside `charts`, such as `name` and `hardware`, apply to all
charts.

```json
{
  "name": "NemoChonk",
  "charts": {
    "decode": {"metric": "Aggregate decode", "unit": "tokens per second", "milestones": []},
    "prefill": {"metric": "Prefill at 32K", "unit": "tokens per second", "milestones": []}
  }
}
```

| Field | Contents |
| --- | --- |
| `name`, `metric`, `unit` | Required. |
| `milestones` | Required. Two or more, in date order. See below. |
| `title`, `subtitle` | Optional. The default title is `<name> progression`. |
| `hardware` | Optional list. The default is `AMD Strix Halo`, `gfx1151`. |
| `goal` | Optional. A value to mark with a dashed line. |
| `callouts` | Optional notes: `title`, `text`, `near` (a milestone's pull request number) and `width` in pixels. The script finds free space for them. |
| `footer` | Optional list of one or two lines. |

Each milestone has a `value`, `date` (`YYYY-MM-DD`), `author`, `label` and,
optionally, `pr`. Milestones with the same `stage` get the same color. The last
milestone is always gold. Use `also` for related work that did not set a new
value: a list of entries with `author`, `label` and, optionally, `pr`.

If lower values are better, say so in `unit`. The steps then go down.

Use only values that a pull request or README reports. If the workloads are
different, for example in the number of sessions, say so in `footer`. For
prefill, use one prompt length for the full chart and name it in `metric`.
