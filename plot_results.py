"""Draw the README checkpoint comparison from the archived benchmark CSV."""

from analyze import ARCHIVE, LABELS, read_runs

CHART = ARCHIVE.with_name("checkpoint-outcomes.svg")
COLORS = {
    "Full score at end": ("#D9F3E8", "#045B47"),
    "Full score only earlier": ("#FFE6CE", "#8E3908"),
    "Never reached 1,000": ("#E8EDF5", "#3C4E6C"),
}


def chart(groups):
    seeds = sorted(next(iter(groups.values())))
    if seeds != list(range(5)):
        raise ValueError("The README chart expects seeds 0–4")
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="980" height="480" viewBox="0 0 980 480" role="img" aria-labelledby="title desc">',
        '<title id="title">Final evaluation return by training seed</title>',
        '<desc id="desc">Each cell shows the mean reward over five evaluation episodes at the last update. Orange cells reached 1,000 earlier but finished below it.</desc>',
        '<rect width="980" height="480" rx="16" fill="#FAFBFD"/>',
        '<g font-family="DejaVu Sans, Arial, sans-serif" fill="#172F4A" font-size="18">',
        '<text x="28" y="43" font-size="26" font-weight="bold">Final evaluation return by training seed</text>',
    ]
    for x, (name, (bg, fg)) in zip((30, 322, 649), COLORS.items()):
        out.append(
            f'<rect x="{x}" y="65" width="20" height="20" rx="4" fill="{bg}" stroke="{fg}"/>'
        )
        out.append(f'<text x="{x + 30}" y="82" fill="{fg}">{name}</text>')
    for seed in seeds:
        out.append(f'<text x="{352 + 132 * seed}" y="125" text-anchor="middle">Seed {seed}</text>')
    for i, (key, label) in enumerate(LABELS.items()):
        y = 137 + 51 * i + 10 * (i // 2)
        out.append(f'<text x="28" y="{y + 29}">{label}</text>')
        for seed in seeds:
            run = groups[key][seed]
            score = run["final_return"]
            category = 0 if score == 1000 else 1 if run["first_hit"] is not None else 2
            status = list(COLORS)[category]
            bg, fg = COLORS[status]
            x = 352 + 132 * seed
            out.append(
                f'<rect x="{x - 62}" y="{y}" width="124" height="44" rx="6" fill="{bg}"><title>{status}</title></rect>'
            )
            formatted = f"{score:,.0f}" if score.is_integer() else f"{score:,.1f}"
            out.append(
                f'<text x="{x}" y="{y + 29}" text-anchor="middle" fill="{fg}" font-weight="bold">{formatted}</text>'
            )
    return "\n".join([*out, "</g>", "</svg>", ""])


if __name__ == "__main__":
    CHART.write_text(chart(read_runs()), encoding="utf-8")
