"""SEC filing text cleaning."""

import re


NAV = re.compile(
    r"(?:back to )?table of contents",
    re.I
)

PAGE = re.compile(
    r"(?:page\s+)?\d{1,3}(?:\s+of\s+\d{1,3})?",
    re.I
)


def clean_filing(text: str) -> str:
    """Remove SEC navigation artifacts while preserving financial data."""

    lines = text.splitlines()

    nonempty = [
        i for i, line in enumerate(lines)
        if line.strip()
    ]

    drop = set()

    for pos, i in enumerate(nonempty):
        line = lines[i].strip()

        if NAV.fullmatch(line):
            drop.add(i)

            # Remove a preceding page number.
            if pos and PAGE.fullmatch(
                lines[nonempty[pos - 1]].strip()
            ):
                drop.add(nonempty[pos - 1])

        elif re.fullmatch(
            r"(?:page\s+)?\d{1,3}\s+table of contents",
            line,
            re.I
        ):
            drop.add(i)

    cleaned = "\n".join(
        line for i, line in enumerate(lines)
        if i not in drop
    )

    return re.sub(
        r"\n(?:[ \t]*\n)+",
        "\n\n",
        cleaned
    ).strip()