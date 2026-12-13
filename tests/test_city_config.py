from pathlib import Path

import pytest
from pydantic import ValidationError

from shade_core.config import CityConfig, load_city

CITIES_DIR = Path(__file__).parent.parent / "cities"


def test_load_cordoba() -> None:
    city = load_city(CITIES_DIR / "cordoba.yaml")
    assert city.id == "cordoba"
    assert city.timezone == "Europe/Madrid"
    assert city.crs == "EPSG:25830"
    assert city.bbox == (339604, 4189913, 346594, 4200246)
    assert city.area == "cities/cordoba/area.geojson"
    assert city.resolution_m == 1.0
    assert city.horizon_sectors == 64
    assert city.attribution  # IGN attribution is a license requirement


def test_every_city_file_validates() -> None:
    files = list(CITIES_DIR.glob("*.yaml"))
    assert files
    for path in files:
        load_city(path)


def test_a_file_caught_mid_save_reads_as_a_value_error(tmp_path: Path) -> None:
    """``yaml.YAMLError`` descends from Exception, and every caller guards for ValueError.

    An editor writing half a line is an everyday state, and letting the
    parser's own exception through meant that ``except (OSError, ValueError)``
    -- which is what the CLI, the console and ``verify`` all write around this
    call -- did not catch it.
    """
    broken = tmp_path / "roto.yaml"
    broken.write_text('id: roto\nname: "sin cerrar\n', encoding="utf-8")

    with pytest.raises(ValueError) as raised:
        load_city(broken)

    assert "roto.yaml" in str(raised.value), "name the file that cannot be read"


def test_unordered_bbox_rejected() -> None:
    data = load_city(CITIES_DIR / "cordoba.yaml").model_dump()
    data["bbox"] = (349000, 4192000, 341000, 4199000)  # min_x > max_x
    with pytest.raises(ValidationError):
        CityConfig.model_validate(data)


def test_unknown_timezone_rejected() -> None:
    data = load_city(CITIES_DIR / "cordoba.yaml").model_dump()
    data["timezone"] = "Europe/Cordoba"
    with pytest.raises(ValidationError):
        CityConfig.model_validate(data)


def test_the_leaf_calendar_is_inside_the_year_and_half_open() -> None:
    from datetime import date

    from shade_core.config import LeafCalendarConfig

    calendar = LeafCalendarConfig(leaf_on="04-10", leaf_off="12-01")
    assert not calendar.has_leaves(date(2026, 4, 9))
    assert calendar.has_leaves(date(2026, 4, 10)), "leaf_on is included"
    assert calendar.has_leaves(date(2026, 9, 21)), "21 Sep shares a rung with 21 Mar, not leaves"
    assert not calendar.has_leaves(date(2026, 3, 21))
    assert calendar.has_leaves(date(2026, 11, 30))
    assert not calendar.has_leaves(date(2026, 12, 1)), "leaf_off is excluded"
    assert not calendar.has_leaves(date(2024, 2, 29)), "any year, leap ones too"


@pytest.mark.parametrize(
    ("leaf_on", "leaf_off"), [("12-01", "04-10"), ("02-29", "12-01"), ("4-10", "12-01")]
)
def test_a_bad_leaf_calendar_is_refused(leaf_on: str, leaf_off: str) -> None:
    from shade_core.config import LeafCalendarConfig

    with pytest.raises(ValidationError):
        LeafCalendarConfig(leaf_on=leaf_on, leaf_off=leaf_off)
