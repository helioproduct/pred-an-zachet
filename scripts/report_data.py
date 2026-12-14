"""Воспроизведение описательных статистик и рисунка для REPORT.md. Python 3.9+."""
import csv
from collections import Counter, defaultdict
from datetime import datetime
from itertools import combinations
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
NORMAL = "anomaly-free/anomaly-free"
VAL = ([f"valve1/{i}" for i in range(4)] + ["valve2/0"]
       + [f"other/{i}" for i in (1, 2, 3, 4, 6, 10, 11)])


def read(folder):
    runs = {}
    for file in sorted(folder.glob("*/*.csv")):
        name = file.relative_to(folder).with_suffix("").as_posix()
        rows = []
        with file.open(encoding="utf-8-sig") as stream:
            for record in csv.DictReader(stream, delimiter=";"):
                time = datetime.fromisoformat(record.pop("datetime"))
                values = {k: float(v) for k, v in record.items()}
                if name == NORMAL:
                    values.update(anomaly=0, changepoint=0)
                rows.append(dict(time=time, **values))
        runs[name] = rows
    if NORMAL not in runs:
        raise ValueError(f"Проверьте путь к TASK: {folder}")
    return runs


def key(row):
    return tuple(sorted((k, v) for k, v in row.items() if k not in ("anomaly", "changepoint")))


def audit(runs):
    labels = {}
    groups = defaultdict(Counter)
    gaps = Counter()
    for name, rows in runs.items():
        labels[name] = {key(r): r["anomaly"] for r in rows}
        flags = [r["anomaly"] for r in rows]
        gaps.update((b["time"] - a["time"]).total_seconds() for a, b in zip(rows, rows[1:]))
        groups[name.split("/")[0]].update(
            files=1, rows=len(rows), anomaly=int(sum(flags)),
            starts=sum(b > a for a, b in zip([0] + flags, flags)),
            changes=int(sum(r["changepoint"] for r in rows)))
    print(dict(groups), sum(groups.values(), Counter()), gaps)
    shared = set()
    for a, b in combinations(labels, 2):
        overlap = labels[a].keys() & labels[b].keys()
        if not overlap:
            continue
        if NORMAL in (a, b):
            shared.update(overlap)
        print(a, b, "совпадений", len(overlap), "разных меток",
              "—" if NORMAL in (a, b) else sum(labels[a][k] != labels[b][k] for k in overlap))
    train = [r for r in runs[NORMAL] if key(r) not in shared]
    print("Уникальных измерений", len(set().union(*labels.values())))
    print("Число экспериментов на валидации и тесте", len(VAL), len(set(runs) - set(VAL) - {NORMAL}))
    for group in ("train", "valve1", "valve2", "other"):
        sample = train if group == "train" else [
            r for name in VAL if name.startswith(group + "/") for r in runs[name] if not r["anomaly"]]
        print(group, len(sample), medians(sample, ["Accelerometer1RMS", "Volume Flow RateRMS", "Current"]))


def medians(rows, sensors):
    return [round(median(r[k] for r in rows), 3) for k in sensors]


def plot(rows):
    start = next(i for i, r in enumerate(rows) if r["anomaly"])
    end = next(i for i in range(start, len(rows)) if not rows[i]["anomaly"])
    for offset in (-60, 0, 120):
        window = rows[start + offset:start + offset + 60]
        print(window[0]["time"], window[-1]["time"],
              medians(window, ["Accelerometer1RMS", "Accelerometer2RMS", "Volume Flow RateRMS"]))
    minutes = [(r["time"] - rows[0]["time"]).total_seconds() / 60 for r in rows]
    x = lambda t: 80 + 44 * t
    left, right = x(minutes[start]), x(minutes[end])
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 500" width="1000" height="500">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="Arial, sans-serif" font-size="16" fill="#243b53">',
           f'<text x="{(left+right)/2}" y="34" text-anchor="middle" fill="#904416">Размеченная аномалия</text>']
    for n, (sensor, title, ticks) in enumerate([
            ("Accelerometer1RMS", "Вибрация первого датчика", [0, 0.2, 0.4, 0.6, 0.8]),
            ("Volume Flow RateRMS", "Расход воды", [100, 110, 120, 130, 140])]):
        top = 60 + 210 * n
        y = lambda v: top + 155 * (ticks[-1] - v) / (ticks[-1] - ticks[0])
        svg += [f'<text x="80" y="{top-16}" font-weight="bold">{title}</text>',
                f'<rect x="{left}" width="{right-left}" y="{top}" height="155" fill="#ffe8ce"/>']
        for tick in ticks:
            label = str(tick).replace(".", ",")
            svg += [f'<text x="68" y="{y(tick)+5}" text-anchor="end">{label}</text>',
                    f'<path d="M80 {y(tick)} H960" stroke="#d7e0e8"/>']
        assert all(ticks[0] <= r[sensor] <= ticks[-1] for r in rows)
        points = " ".join(f'{x(t):.1f},{y(r[sensor]):.1f}' for t, r in zip(minutes, rows))
        svg.append(f'<polyline points="{points}" stroke="#076a78" fill="none" stroke-width="1.6"/>')
    for t in range(0, 21, 2):
        svg.append(f'<text x="{x(t)}" y="451" text-anchor="middle">{t}</text>')
    svg += ['<text x="520" y="485" text-anchor="middle">Время от начала опыта, мин</text>', '</g></svg>']
    output = ROOT / "figures" / "other_6.svg"
    output.parent.mkdir(exist_ok=True)
    output.write_text("\n".join(svg) + "\n", encoding="utf-8")


if __name__ == "__main__":
    data = read(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent / "TASK")
    audit(data)
    plot(data["other/6"])
