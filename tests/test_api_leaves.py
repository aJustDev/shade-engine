"""The leaf state through the API (fase 14): by parameter, or by the city's calendar."""

from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient
from pyproj import Transformer

from conftest import GROVE_DECIDUOUS_CROWN, GROVE_EVERGREEN_CROWN, grove_centre, grove_config
from shade_api.app import create_app
from shade_api.settings import ApiSettings


@pytest.fixture(scope="module")
def grove_client(
    grove_city: Path, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[TestClient]:
    root = tmp_path_factory.mktemp("grove_api")
    cities_dir = root / "cities"
    cities_dir.mkdir()
    config = grove_config(root)
    (cities_dir / "grove.yaml").write_text(yaml.safe_dump(config.model_dump(mode="json")))
    settings = ApiSettings(
        cities_dir=cities_dir,
        artifacts_root=grove_city.parent.parent,
        cors_origins=["https://example.test"],
        rate_limit_enabled=False,
    )
    with TestClient(create_app(settings)) as client:
        yield client


def _lonlat(box: tuple[float, float, float, float]) -> tuple[float, float]:
    to_wgs84 = Transformer.from_crs("EPSG:25830", "EPSG:4326", always_xy=True)
    lon, lat = to_wgs84.transform(*grove_centre(box))
    return lon, lat


def _shade(
    client: TestClient, box: tuple[float, float, float, float], **params: str
) -> dict[str, object]:
    lon, lat = _lonlat(box)
    response = client.get("/v1/shade", params={"city": "grove", "lat": lat, "lon": lon, **params})
    assert response.status_code == 200, response.text
    body: dict[str, object] = response.json()
    return body


def test_under_a_deciduous_crown_the_parameter_decides(grove_client: TestClient) -> None:
    leafy = _shade(grove_client, GROVE_DECIDUOUS_CROWN, at="2026-12-21T13:00", leaves="true")
    assert (leafy["state"], leafy["shade_type"], leafy["leaves"]) == ("shade", "vegetation", True)
    bare = _shade(grove_client, GROVE_DECIDUOUS_CROWN, at="2026-12-21T13:00", leaves="false")
    assert (bare["state"], bare["leaves"]) == ("sun", False)


def test_without_the_parameter_the_calendar_of_the_date_decides(grove_client: TestClient) -> None:
    """21 March and 21 September: the same sun, opposite leaves."""
    march = _shade(grove_client, GROVE_DECIDUOUS_CROWN, at="2026-03-21T13:00")
    september = _shade(grove_client, GROVE_DECIDUOUS_CROWN, at="2026-09-21T13:00")
    assert (march["state"], march["leaves"]) == ("sun", False)
    assert (september["state"], september["shade_type"], september["leaves"]) == (
        "shade",
        "vegetation",
        True,
    )


def test_an_evergreen_crown_shades_all_year(grove_client: TestClient) -> None:
    bare = _shade(grove_client, GROVE_EVERGREEN_CROWN, at="2026-01-15T13:00")
    assert (bare["state"], bare["shade_type"], bare["leaves"]) == ("shade", "vegetation", False)


def test_the_timeline_follows_the_leaves(grove_client: TestClient) -> None:
    lon, lat = _lonlat(GROVE_DECIDUOUS_CROWN)
    params = {"city": "grove", "lat": lat, "lon": lon, "date": "2026-01-15"}
    bare = grove_client.get("/v1/shade/timeline", params=params).json()
    leafy = grove_client.get("/v1/shade/timeline", params={**params, "leaves": "true"}).json()
    assert bare["leaves"] is False and leafy["leaves"] is True
    assert {interval["state"] for interval in leafy["intervals"]} == {"shade"}
    assert "sun" in {interval["state"] for interval in bare["intervals"]}
