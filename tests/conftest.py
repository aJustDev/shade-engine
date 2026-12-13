import os
import shutil
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import OperationalError

import laz_fixture
import synthetic
from shade_api.app import create_app
from shade_api.settings import ApiSettings
from shade_core.config import CityConfig
from shade_core.horizon import HorizonGrid, compute_horizon_reference
from shade_core.shade import ShadeScene
from shade_pipeline.build import build_city
from shade_pipeline.sources import LocalDirectory


@pytest.fixture(scope="session")
def cube_grid() -> HorizonGrid:
    """Horizon of the 20 m cube scene; computed once, reused across test files."""
    dsm, dtm = synthetic.cube_scene()
    return compute_horizon_reference(dsm, dtm, synthetic.RESOLUTION_M, max_distance_m=80.0)


@pytest.fixture(scope="session")
def cube_shade_scene(cube_grid: HorizonGrid) -> ShadeScene:
    dsm, dtm = synthetic.cube_scene()
    return ShadeScene(horizon=cube_grid, landcover=synthetic.cube_landcover(), dsm=dsm, dtm=dtm)


@pytest.fixture(scope="session")
def tree_shade_scene() -> ShadeScene:
    dsm, dtm, landcover, canopy = synthetic.tree_scene()
    grid = compute_horizon_reference(dsm, dtm, synthetic.RESOLUTION_M, max_distance_m=40.0)
    return ShadeScene(horizon=grid, landcover=landcover, canopy=canopy, dsm=dsm, dtm=dtm)


# The built-city fixture config, at real Cordoba UTM coordinates so lat/lon
# queries through the API resolve into the scene. Single source of truth for
# every test that needs the city's georeference or metadata.
CUBE_CITY = CityConfig(
    id="cube",
    name="Cube",
    country="ES",
    timezone="Europe/Madrid",
    crs="EPSG:25830",
    bbox=(
        synthetic.UTM_ORIGIN[0] + 20.0,
        synthetic.UTM_ORIGIN[1] + 20.0,
        synthetic.UTM_ORIGIN[0] + 100.0,
        synthetic.UTM_ORIGIN[1] + 100.0,
    ),
    resolution_m=1.0,
    horizon_sectors=64,
    horizon_max_distance_m=20.0,
    attribution=["Synthetic LiDAR (test fixture)"],
)


@pytest.fixture(scope="session")
def built_city(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Full pipeline run over the cube LAZ; returns the artifact directory.

    The city bbox is the inner 80x80 of the synthetic scene and max_distance
    is 20 m, so the padded bbox is exactly the full 120x120 scene: coverage
    passes with nothing to spare, exercising the padding arithmetic end to
    end. The golden NEAR point stays inside the inner bbox.
    """
    root = tmp_path_factory.mktemp("built_city")
    lidar_dir = root / "lidar"
    lidar_dir.mkdir()
    laz_fixture.write_cube_laz(lidar_dir / "cube.laz", origin=synthetic.UTM_ORIGIN)
    return build_city(CUBE_CITY, LocalDirectory(lidar_dir), root / "data")


def write_cube_area(path: Path) -> Path:
    """A computation area over the western half of ``CUBE_CITY``, in WGS84.

    Written through the tool's own normalizer, so the fixture exercises the
    same file format a user would produce with ``shade-engine area --write``.
    """
    import shapely
    import shapely.ops
    from pyproj import Transformer

    from shade_pipeline.area import DrawnArea, area_geojson

    min_x, min_y, max_x, max_y = CUBE_CITY.bbox
    western = shapely.box(min_x, min_y, (min_x + max_x) / 2.0, max_y)
    to_wgs84 = Transformer.from_crs(CUBE_CITY.crs, "EPSG:4326", always_xy=True)
    path.write_text(
        area_geojson(
            DrawnArea(
                projected=western,
                wgs84=shapely.ops.transform(to_wgs84.transform, western),
                features=1,
                repaired=False,
            ),
            CUBE_CITY.id,
        ),
        encoding="utf-8",
    )
    return path


@pytest.fixture(scope="session")
def masked_city(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """``built_city``'s twin, built with a computation area over its west half.

    Same bbox, same rasters, same georeference: only half of it was computed.
    Everything that reads an artifact has to tell that half from the other,
    because the uncovered cubes are zeros and zeros mean "open sky".
    """
    root = tmp_path_factory.mktemp("masked_city")
    lidar_dir = root / "lidar"
    lidar_dir.mkdir()
    laz_fixture.write_cube_laz(lidar_dir / "cube.laz", origin=synthetic.UTM_ORIGIN)
    config = CUBE_CITY.model_copy(update={"area": str(write_cube_area(root / "area.geojson"))})
    return build_city(config, LocalDirectory(lidar_dir), root / "data")


BY_CAUSE_FILENAMES = ("horizon_evergreen.tif", "horizon_deciduous.tif", "leaf_habit.tif")


def legacy_copy(artifact_dir: Path, target: Path) -> Path:
    """An artifact directory as it was before fase 14: no skylines by cause."""
    shutil.copytree(artifact_dir, target)
    for name in BY_CAUSE_FILENAMES:
        (target / name).unlink(missing_ok=True)
    return target


@pytest.fixture(scope="session")
def legacy_city(built_city: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """``built_city`` without the skylines by cause: what every city on disk is until rebuilt.

    The tiles of such a directory are the two disjoint sets of schema 2, and
    that path stays until every city is rebuilt (fase 14, step 10).
    """
    return legacy_copy(built_city, tmp_path_factory.mktemp("legacy_city") / "cube" / "v1")


GROVE_DECIDUOUS_CROWN = (40.0, 48.0, 40.0, 48.0)  # x0, x1, y0, y1 in scene metres
GROVE_EVERGREEN_CROWN = (70.0, 78.0, 60.0, 68.0)
GROVE_BLOCK = (55.0, 65.0, 20.0, 30.0)


def write_grove_laz(path: Path) -> None:
    """Ground, one block and two rough crowns, one first return per cell."""
    import numpy as np

    size = synthetic.SIZE
    row, col = np.mgrid[0:size, 0:size]
    x = (col + 0.5).astype(np.float64).ravel()
    y = (size - row - 0.5).astype(np.float64).ravel()

    def inside(box: tuple[float, float, float, float]) -> np.ndarray:
        x0, x1, y0, y1 = box
        mask: np.ndarray = (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
        return mask

    rng = np.random.default_rng(14)
    crown = inside(GROVE_DECIDUOUS_CROWN) | inside(GROVE_EVERGREEN_CROWN)
    block = inside(GROVE_BLOCK)
    z = np.where(crown, 8.0 + rng.uniform(0, 1.5, len(x)), np.where(block, 15.0, 0.0))
    classification = np.where(crown, 5, np.where(block, 6, 2)).astype(np.uint8)
    origin_x, origin_y = synthetic.UTM_ORIGIN
    laz_fixture.write_laz(path, x + origin_x, y + origin_y, z, classification)


def grove_centre(box: tuple[float, float, float, float]) -> tuple[float, float]:
    x0, x1, y0, y1 = box
    return synthetic.UTM_ORIGIN[0] + (x0 + x1) / 2, synthetic.UTM_ORIGIN[1] + (y0 + y1) / 2


def grove_config(root: Path) -> CityConfig:
    """``CUBE_CITY`` as the grove: a plane tree and a stone pine with their inventory."""
    from shade_core.config import LeafCalendarConfig, LeafHabitConfig

    (root / "trees").mkdir(parents=True, exist_ok=True)
    (dx, dy), (ex, ey) = grove_centre(GROVE_DECIDUOUS_CROWN), grove_centre(GROVE_EVERGREEN_CROWN)
    (root / "trees" / "inventory.csv").write_text(
        f"x,y,especie\n{dx},{dy},126\n{ex},{ey},108\n0,0,126\n", encoding="utf-8"
    )
    (root / "leaf-habit.csv").write_text(
        "especie_id,nom_cientific,habit,reason\n"
        "126,Platanus x acerifolia,deciduous,description\n"
        "108,Pinus pinea,evergreen,description\n",
        encoding="utf-8",
    )
    return CUBE_CITY.model_copy(
        update={
            "id": "grove",
            "leaf_habit": LeafHabitConfig(
                inventory=[str(root / "trees" / "*.csv")],
                x_column="x",
                y_column="y",
                species_column="especie",
                table=str(root / "leaf-habit.csv"),
                calendar=LeafCalendarConfig(leaf_on="04-10", leaf_off="12-01"),
            ),
        }
    )


@pytest.fixture(scope="session")
def grove_city(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A fase 14 city with both habits: a deciduous crown, an evergreen one and a block."""
    root = tmp_path_factory.mktemp("grove")
    (root / "lidar").mkdir()
    write_grove_laz(root / "lidar" / "grove.laz")
    return build_city(grove_config(root), LocalDirectory(root / "lidar"), root / "data")


@pytest.fixture(scope="session")
def routed_city(built_city: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """``built_city`` copy with the pedestrian graph artifact built on top.

    A copy, never the session fixture itself: tests of the graph-less
    behavior (503, actionable FileNotFoundError) rely on ``built_city``
    staying graph-free.
    """
    import graph_fixture
    from shade_pipeline.graph import build_graph

    root = tmp_path_factory.mktemp("routed_city")
    artifact_dir = root / "cube" / "v1"
    shutil.copytree(built_city, artifact_dir)
    build_graph(CUBE_CITY, artifact_dir, graph_fixture.SyntheticWalkSource())
    return artifact_dir


@pytest.fixture(scope="session")
def api_settings(built_city: Path, tmp_path_factory: pytest.TempPathFactory) -> ApiSettings:
    """Settings pointing at the built fixture city plus a ghost city.

    The ghost has a valid YAML but no artifacts: the registry must skip it.
    Rate limiting is off; the dedicated limits test builds its own app.
    """
    cities_dir = tmp_path_factory.mktemp("api_cities")
    (cities_dir / "cube.yaml").write_text(yaml.safe_dump(CUBE_CITY.model_dump(mode="json")))
    ghost = CUBE_CITY.model_copy(update={"id": "ghost"})
    (cities_dir / "ghost.yaml").write_text(yaml.safe_dump(ghost.model_dump(mode="json")))
    return ApiSettings(
        cities_dir=cities_dir,
        artifacts_root=built_city.parent.parent,
        cors_origins=["https://example.test"],
        rate_limit_enabled=False,
    )


@pytest.fixture(scope="session")
def client(api_settings: ApiSettings) -> Iterator[TestClient]:
    """API test client; the context manager runs the lifespan (registry load)."""
    with TestClient(create_app(api_settings)) as instance:
        yield instance


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEST_DATABASE_URL = "postgresql+psycopg://shade:shade@localhost:5432/shade"


@pytest.fixture(scope="session")
def parking_db() -> Iterator[Engine]:
    """Engine bound to a scratch PostGIS database with migrations applied.

    Skips when no server is reachable (local runs without the compose db);
    in CI the postgis service container is mandatory, so unreachable there
    is a hard failure, never a silent skip. A scratch database with a
    unique name keeps pytest away from dev data imported into the compose
    database on the same port, and running ``alembic upgrade head`` here
    means every DB test also proves the migrations apply.
    """
    admin_url = os.environ.get("SHADE_TEST_DATABASE_URL", DEFAULT_TEST_DATABASE_URL)
    admin = create_engine(
        admin_url, connect_args={"connect_timeout": 2}, isolation_level="AUTOCOMMIT"
    )
    try:
        with admin.connect() as conn:
            conn.execute(text("SELECT 1"))
    except OperationalError as exc:
        admin.dispose()
        if os.environ.get("CI"):
            raise RuntimeError(f"PostGIS unreachable in CI at {admin_url}") from exc
        pytest.skip(f"no PostGIS server at {admin_url}")
    scratch = f"shade_test_{uuid.uuid4().hex[:8]}"
    with admin.connect() as conn:
        conn.execute(text(f'CREATE DATABASE "{scratch}"'))
    scratch_url = make_url(admin_url).set(database=scratch).render_as_string(hide_password=False)
    alembic_config = Config(str(REPO_ROOT / "alembic.ini"))
    alembic_config.set_main_option("sqlalchemy.url", scratch_url)
    command.upgrade(alembic_config, "head")
    engine = create_engine(scratch_url)
    yield engine
    engine.dispose()
    with admin.connect() as conn:
        conn.execute(text(f'DROP DATABASE "{scratch}" WITH (FORCE)'))
    admin.dispose()
