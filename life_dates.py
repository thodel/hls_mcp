"""Birth and death dates of an HLS person, checked against the article itself.

The HLS CSV export swaps ``bio.birth_date`` and ``bio.death_date`` for some
persons: Hans Waldmann (018054) comes as birth 1489-04-06, death 1435, while
his article reads «um 1435 Blickensdorf …, 6.4.1489 Zürich». Measured
20.12.2026 on ``hls_articles.csv``: 850 of 24,277 bio articles are swapped,
almost all with a qualified birth year («um», «vor», «nach»), almost all
before 1800. The export is not ours to fix, so the import checks every pair
against the lead of the article, where the HLS marks birth with the span class
``hls-dnais`` and death with ``hls-ddec``.

The rule is conservative: the pair is swapped only when it is impossible as
exported (death before birth) and the reversed pair agrees with the lead better
than the pair as exported. The values themselves
are kept (the CSV has full ISO dates where the lead has «6.4.1489»), only their
order changes. A person whose lead marks neither date keeps the pair as is.
"""

from __future__ import annotations

import re

# The first paragraph of the first text unit is the lead: «um 1435 Blickensdorf
# (Gemeinde Baar), 6.4.1489 Zürich, … Sohn des Hans …». Parents and spouses
# carry their own hls-ddec spans further on, so the lead is cut before them.
_LEAD = re.compile(r"<p\b[^>]*>(.*?)</p>", re.S)
_LEAD_END = re.compile(
    r'<span class="hls-alli"'
    r"|\b(?:Sohn|Tochter|Enkel|Enkelin|Bruder|Schwester|Neffe|Nichte|Witwe)\b"
)
_SPAN = re.compile(r'<span class="hls-(dnais|ddec)"[^>]*>(.*?)</span>', re.S)
_SPAN_YEAR = re.compile(r"(?<!\d)(\d{3,4})(?!\d)")
_FIELD_YEAR = re.compile(r"\s*(-?\d{1,4})")


def field_year(value: str | None) -> int | None:
    """The year of a CSV date field: '1489-04-06' -> 1489, '1435' -> 1435."""
    match = _FIELD_YEAR.match(value or "")
    return int(match.group(1)) if match else None


def lead_years(content_html: str | None) -> tuple[int | None, int | None]:
    """Birth and death year as the article's lead marks them, or None each."""
    match = _LEAD.search(content_html or "")
    if not match:
        return None, None
    lead = _LEAD_END.split(match.group(1), maxsplit=1)[0]
    found: dict[str, int | None] = {"dnais": None, "ddec": None}
    for kind, text in _SPAN.findall(lead):
        if found[kind] is None:
            year = _SPAN_YEAR.search(re.sub(r"<[^>]+>", "", text))
            found[kind] = int(year.group(1)) if year else None
    return found["dnais"], found["ddec"]


def reconcile(birth: str, death: str, content_html: str | None) -> tuple[str, str]:
    """Return (birth, death), swapped if the article says the export swapped them."""
    by, dy = field_year(birth), field_year(death)
    # Only an impossible pair is touched. Where the lead marks no birth, the
    # export writes a death interval into the two fields («zwischen 1511 und
    # 1514» -> 1511, 1514; Bartolomeo Piatti, 012881) — in order, not swapped,
    # and the lead's death year matching the «birth» field must not flip it.
    if by is None or dy is None or dy >= by:
        return birth, death
    born, died = lead_years(content_html)
    if born is None and died is None:
        return birth, death

    def agreement(b: int | None, d: int | None) -> int:
        return (b is not None and b == born) + (d is not None and d == died)

    if agreement(dy, by) > agreement(by, dy):
        return death, birth
    return birth, death
