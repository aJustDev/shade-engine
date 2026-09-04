"""The ``cadastre`` step: what it writes, what it patches, and when it refuses.

The fetch itself is tested next door; here the service is a stub that answers
a fixed set of polygons, and what is under test is the layer on disk, the
summary beside it and the manifest that has to agree with both.
"""

import json
import shutil
from pathlib import Path

import httpx
import pytest
import shapely.geometry

from conftest import CUBE_CITY
from shade_core import artifacts
from shade_pipeline.cadastre import (
    CADASTRE_FILENAME,
    CADASTRE_SUMMARY_FILENAME,
    CATASTRO_ATTRIBUTION,
    CadastreError,
    CadastreResult,
    CadastreSource,
)
from shade_pipeline.cadastre_layer import declare_in_manifest, write_cadastre_layer
from shade_pipeline.tiles import MANIFEST_FILENAME, TILES_DIRNAME


class _Answers:
    """A source whose report is decided up front, network and cache aside."""

    def __init__(self, result: CadastreResult) -> None:
        self.result = result

    def fetch_report(
        self, _bbox: object, _crs: str, *, progress: object = None, events: object = None
    ) -> CadastreResult:
        return self.result


def _city(built_city: Path, tmp_path: Path) -> Path:
    """A private copy: the session fixture must not grow a ``tiles/`` directory."""
    target = tmp_path / "city"
    shutil.copytree(built_city, target)
    return target


def _shed(artifact_dir: Path) -> shapely.geometry.Polygon:
    min_x, min_y, _, _ = artifacts.load_metadata(artifact_dir).bbox
    return shapely.geometry.box(min_x + 10, min_y + 10, min_x + 30, min_y + 30)


def _partial(artifact_dir: Path) -> CadastreResult:
    return CadastreResult(
        polygons=(_shed(artifact_dir),),
        windows=4,
        fetched=2,
        cached=1,
        failed=1,
        failures=("0,0-500,500: CadastreError: Area of extension out of limits",),
    )


def test_the_step_writes_the_layer_and_its_summary(built_city: Path, tmp_path: Path) -> None:
    city = _city(built_city, tmp_path)
    lines: list[str] = []

    result = write_cadastre_layer(
        CUBE_CITY,
        city,
        _Answers(_partial(city)),  # type: ignore[arg-type]
        progress=lines.append,
    )

    tiles_dir = city / TILES_DIRNAME
    assert result.failed == 1
    assert len(json.loads((tiles_dir / CADASTRE_FILENAME).read_text())["features"]) == 1
    assert json.loads((tiles_dir / CADASTRE_SUMMARY_FILENAME).read_text()) == {
        "windows": 4,
        "fetched": 2,
        "cached": 1,
        "failed": 1,
        "split": 0,
        "buildings": 1,
    }
    assert any("window lost" in line and "out of limits" in line for line in lines)
    assert any("from 3 of 4 windows, 1 lost" in line for line in lines)


def test_a_manifest_that_already_exists_is_patched_not_rewritten(
    built_city: Path, tmp_path: Path
) -> None:
    """The step can run after the render: two keys and the credit, nothing else."""
    tiles_dir = tmp_path / "city" / TILES_DIRNAME
    tiles_dir.mkdir(parents=True)
    before = {"schema_version": 2, "instants": [], "attribution": ["PNOA"]}
    (tiles_dir / MANIFEST_FILENAME).write_text(json.dumps(before))
    (tiles_dir / CADASTRE_FILENAME).write_text('{"type": "FeatureCollection", "features": []}')
    (tiles_dir / CADASTRE_SUMMARY_FILENAME).write_text(
        json.dumps({"windows": 2, "fetched": 2, "cached": 0, "failed": 0, "buildings": 3})
    )

    assert declare_in_manifest(tiles_dir) is True
    manifest = json.loads((tiles_dir / MANIFEST_FILENAME).read_text())

    assert manifest["cadastre_url"].startswith(f"{CADASTRE_FILENAME}?v=")
    assert manifest["cadastre"]["buildings"] == 3
    assert manifest["attribution"] == ["PNOA", CATASTRO_ATTRIBUTION]
    assert manifest["instants"] == []

    # And the reverse: the layer gone, the manifest stops claiming it.
    (tiles_dir / CADASTRE_FILENAME).unlink()
    assert declare_in_manifest(tiles_dir) is True
    manifest = json.loads((tiles_dir / MANIFEST_FILENAME).read_text())
    assert "cadastre_url" not in manifest and "cadastre" not in manifest
    assert manifest["attribution"] == ["PNOA"]
    # Nothing to declare and nothing claimed: no write.
    assert declare_in_manifest(tiles_dir) is False


def test_no_manifest_yet_is_not_an_error(tmp_path: Path) -> None:
    """The chain's order: the step runs before the render more often than after."""
    tiles_dir = tmp_path / TILES_DIRNAME
    tiles_dir.mkdir()

    assert declare_in_manifest(tiles_dir) is False


def test_a_service_that_answers_nothing_fails_the_step(built_city: Path, tmp_path: Path) -> None:
    """An outage recorded as "nothing here" would never be retried."""
    outage = CadastreResult(
        polygons=(),
        windows=3,
        fetched=0,
        cached=0,
        failed=3,
        failures=tuple(f"w{i}: ReadTimeout" for i in range(3)),
    )
    city = _city(built_city, tmp_path)
    tiles_dir = city / TILES_DIRNAME
    tiles_dir.mkdir()
    (tiles_dir / CADASTRE_FILENAME).write_text("stale")

    with pytest.raises(CadastreError, match="answered none of 3 windows"):
        write_cadastre_layer(
            CUBE_CITY,
            city,
            _Answers(outage),  # type: ignore[arg-type]
            progress=lambda _m: None,
        )

    assert not (tiles_dir / CADASTRE_FILENAME).exists()


def test_nothing_registered_is_an_empty_layer_and_no_file(built_city: Path, tmp_path: Path) -> None:
    """The service answered every window and there was nothing to draw: fine."""
    city = _city(built_city, tmp_path)
    empty = CadastreResult(polygons=(), windows=2, fetched=2, cached=0, failed=0, failures=())
    lines: list[str] = []

    result = write_cadastre_layer(
        CUBE_CITY,
        city,
        _Answers(empty),  # type: ignore[arg-type]
        progress=lines.append,
    )

    assert result.answered == 2
    assert not (city / TILES_DIRNAME / CADASTRE_FILENAME).exists()
    assert any("nothing here" in line for line in lines)


def test_the_real_source_is_what_the_step_expects(tmp_path: Path) -> None:
    """The stub above must not drift from the class it stands in for."""
    source = CadastreSource(
        cache_dir=tmp_path,
        client=httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(503))),
    )
    report = source.fetch_report((0.0, 0.0, 10.0, 10.0), "EPSG:25830")
    assert isinstance(report, CadastreResult)
