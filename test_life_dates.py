"""Geburt und Tod in der richtigen Reihenfolge (Vertauschung im HLS-Export).

Der CSV-Export des HLS liefert für rund 1000 Personen bio.birth_date und
bio.death_date vertauscht. Gemessen am 20.12.2026: Hans Waldmann (018054) kam
als Geburt 1489-04-06, Tod 1435 an, Heinrich Göldli (018071) als 1514-05-15 /
1445 — get_article, get_person und search_persons gaben das so weiter, und der
Bestandsgraph (agentic_historian) baute daraus E67/E69.

Die Leads unten sind die Kopfzeilen der echten Artikel, gekürzt auf die Daten.
Der Lead markiert Geburt mit hls-dnais und Tod mit hls-ddec; er entscheidet.
"""

from __future__ import annotations

import csv
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import db  # noqa: E402
import fix_life_dates  # noqa: E402
import life_dates  # noqa: E402

WALDMANN = ('<div class="hls-article-text-unit"><p><span class="hls-dnais" locale="de">'
            'um 1435</span> Blickensdorf (Gemeinde Baar), <span class="hls-ddec" '
            'locale="de">6.4.1489</span> Zürich, ab 1452 Bürger von Zürich. Sohn des '
            'Hans und der Katharina Schweiger.</p></div>')
GOELDLI = ('<p><span class="hls-dnais" locale="de">vor 1445</span> Zürich, '
           '<span class="hls-ddec" locale="de">15.5.1514</span> Zürich.</p>')
# Ohne Geburtsangabe schreibt der Export ein Todesintervall in die beiden Felder —
# in der richtigen Reihenfolge. Das darf nicht «korrigiert» werden.
PIATTI = ('<p><span class="hls-dnais" locale="de">um 1450</span> Ivrea (Piemont), '
          '<span class="hls-ddec" locale="de">zwischen 1511 und 1514</span> '
          'Madonna del Sasso.</p>')
STEIGER = ('<p><span class="hls-ddec" locale="de">1498/1499</span> vermutlich in '
           'Aigle, von Saanen und Bern. Sohn des Christian.</p>')
# Die Todesdaten der Eltern und der Ehefrau stehen im selben Absatz.
LAZARUS = ('<p>Erstmals erw. <span class="hls-cit" locale="de">1471</span>, '
           '<span class="hls-ddec" locale="de">18.1.1504</span> vermutlich in Zürich. '
           'Wahrscheinlich der Sohn von Heinrich (<span class="hls-ddec" locale="de">'
           '10.3.1435</span>). <span class="hls-alli" locale="de">​</span>Susanna '
           'von Asch (<span class="hls-ddec" locale="de">24.4.1490</span>).</p>')


@pytest.mark.parametrize("html, exported, expected", [
    (WALDMANN, ("1489-04-06", "1435"), ("1435", "1489-04-06")),
    (GOELDLI, ("1514-05-15", "1445"), ("1445", "1514-05-15")),
])
def test_a_swapped_pair_is_put_back_in_order(html, exported, expected):
    assert life_dates.reconcile(*exported, html) == expected


@pytest.mark.parametrize("html, pair", [
    (WALDMANN, ("1435", "1489-04-06")),       # schon richtig: bleibt
    (PIATTI, ("1511", "1514")),               # Todesintervall, in Ordnung
    (STEIGER, ("1498", "1499")),              # dito, ohne dnais
    (LAZARUS, ("1471", "1504-01-18")),        # Elterndaten im Absatz
    ("<p>Ohne Datumsauszeichnung.</p>", ("1600", "1500")),  # nichts zu entscheiden
    ("", ("1489", "")),                       # nur ein Datum
])
def test_a_pair_the_lead_does_not_contradict_stays(html, pair):
    assert life_dates.reconcile(*pair, html) == pair


def test_the_lead_stops_before_parents_and_spouse():
    assert life_dates.lead_years(LAZARUS) == (None, 1504)
    assert life_dates.lead_years(WALDMANN) == (1435, 1489)


# ── durch den Import bis an die Werkzeuge ────────────────────────────────────

FIELDS = ["id", "title", "content_html", "content_text", "category",
          "bio.birth_date", "bio.death_date", "bio.family_name", "bio.first_name"]


def _build(tmp_path, monkeypatch):
    import build_db as builder

    source = tmp_path / "hls.csv"
    with source.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerow({"id": "018054", "title": "Hans Waldmann", "category": "bio",
                         "content_html": WALDMANN, "content_text": "um 1435 Blickensdorf",
                         "bio.birth_date": "1489-04-06", "bio.death_date": "1435",
                         "bio.family_name": "Waldmann", "bio.first_name": "Hans"})
        writer.writerow({"id": "012881", "title": "Bartolomeo Piatti", "category": "bio",
                         "content_html": PIATTI, "content_text": "um 1450 Ivrea",
                         "bio.birth_date": "1511", "bio.death_date": "1514",
                         "bio.family_name": "Piatti", "bio.first_name": "Bartolomeo"})
    database = tmp_path / "hls.db"
    monkeypatch.setattr(builder, "SRC_CSV", str(source))
    monkeypatch.setattr(builder, "OUT_DB", str(database))
    builder.build_db()
    db.set_db_path(str(database))
    return database


def test_the_tools_return_birth_before_death(tmp_path, monkeypatch):
    _build(tmp_path, monkeypatch)

    article = db.get_article("018054")
    assert (article["birth_date"], article["death_date"]) == ("1435", "1489-04-06")
    person = db.get_person("per-018054")
    assert (person["birth_date"], person["death_date"]) == ("1435", "1489-04-06")
    [hit] = db.search_persons("Waldmann")
    assert (hit["birth_date"], hit["death_date"]) == ("1435", "1489-04-06")
    # das Todesintervall bleibt, wie es war
    assert db.get_person("per-012881")["birth_date"] == "1511"


# ── Migration einer bestehenden hls.db ───────────────────────────────────────

def _swap_back(database):
    """Die Datenbank, wie sie vor der Korrektur gebaut wurde."""
    with sqlite3.connect(database) as conn:
        conn.execute("UPDATE articles SET birth_date='1489-04-06', death_date='1435' "
                     "WHERE id='018054'")
        conn.execute("UPDATE persons SET birth_date='1489-04-06', death_date='1435' "
                     "WHERE article_id='018054'")


def test_the_migration_fixes_an_old_database_once(tmp_path, monkeypatch):
    database = _build(tmp_path, monkeypatch)
    _swap_back(database)
    assert db.get_person("per-018054")["death_date"] == "1435"

    assert fix_life_dates.main(["--db", str(database), "--dry-run"]) == 0
    assert db.get_person("per-018054")["death_date"] == "1435"   # dry-run schreibt nicht

    assert fix_life_dates.main(["--db", str(database)]) == 0
    person = db.get_person("per-018054")
    assert (person["birth_date"], person["death_date"]) == ("1435", "1489-04-06")
    assert db.get_article("018054")["birth_date"] == "1435"
    assert db.get_person("per-012881")["birth_date"] == "1511"

    with sqlite3.connect(database) as conn:
        assert fix_life_dates.corrections(conn) == []             # idempotent
        assert fix_life_dates.inverted(conn) == 0
