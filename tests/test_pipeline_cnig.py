"""CNIG driver: tile math, catalog parsing, gated downloads. No network."""

import sys
from collections.abc import Callable
from pathlib import Path
from urllib.parse import parse_qs

import httpx
import numpy as np
import pytest

import laz_fixture
from shade_pipeline.cnig import (
    _MISSING_EXTRA,
    USER_AGENT,
    CnigError,
    CnigSource,
    PlaywrightTokenSource,
    bbox_polygon_wgs84,
    expected_tiles,
    new_client,
    parse_tile_name,
)
from shade_pipeline.rasterize import LIDAR_CLASS_GROUND
from shade_pipeline.sources import CoverageError

# Padded by BUFFER this spans exactly 2x2 tiles of 1 km:
# E {341, 342} x N {4194, 4195} (NW-corner naming).
BBOX = (342200.0, 4194200.0, 342700.0, 4194700.0)
BUFFER = 300.0
TILES = {(341, 4194), (341, 4195), (342, 4194), (342, 4195)}


def _tile_name(e: int, n: int) -> str:
    return f"PNOA-2024-AND-{e}-{n}-H30-NPC01.laz"


def _tile_bytes(tmp_path: Path, e: int, n: int) -> bytes:
    """A real (tiny) LAZ whose header extent is the tile's 1 km square."""
    path = tmp_path / f"src-{e}-{n}.laz"
    x0, y0 = e * 1000.0, (n - 1) * 1000.0
    laz_fixture.write_laz(
        path,
        np.array([x0, x0 + 1000.0, x0, x0 + 1000.0]),
        np.array([y0, y0, y0 + 1000.0, y0 + 1000.0]),
        np.zeros(4),
        np.full(4, LIDAR_CLASS_GROUND, dtype=np.uint8),
    )
    return path.read_bytes()


def _catalog_html(entries: list[tuple[str, str]], total: int) -> str:
    rows = "".join(
        f'<tr><td title="{name}">{name}</td><td>77 MB</td>'
        f'<td><a id="linkDescDir_{sec}" href="./detalleArchivo?sec={sec}">x</a></td></tr>'
        for name, sec in entries
    )
    return f'<input type="hidden" id="totalArchivos" value="{total}"/><table>{rows}</table>'


class FakeCnig:
    """MockTransport handler mimicking the gated CNIG endpoints.

    The real center answers GET with 403 on every endpoint but the viewer
    page (403 before answering), answers ``preAutorizarDescarga`` and
    ``initDescargaDir`` with JSON, and streams the LAZ from ``descargaDir``;
    the fake does the same. Its issued id differs from the catalog sec on
    purpose, so a download form posting the catalog sec instead of the
    issued one fails here the way it would in the field.
    """

    def __init__(
        self,
        catalog: list[str],
        files: dict[str, bytes],
        page_size: int = 20,
        autorizado: str = "S",
        muestra_lic: str = "NO",
    ) -> None:
        self.catalog = catalog
        self.files = files
        self.page_size = page_size
        self.autorizado = autorizado
        self.muestra_lic = muestra_lic
        self.secs = {name: str(1000 + i) for i, name in enumerate(catalog)}
        self.issued = {sec: sec + "99" for sec in self.secs.values()}
        self.name_by_issued = {self.issued[sec]: name for name, sec in self.secs.items()}
        self.pages_requested: list[int] = []
        self.downloads: list[str] = []
        self.download_forms: list[dict[str, str]] = []
        self.tokens: list[str] = []
        self.events: list[str] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("lidar-tercera-cobertura"):
            # The viewer page is the one GET the center answers.
            self.events.append("view")
            return httpx.Response(200, text="<html>viewer</html>")
        # The real center rejects GET on the gated endpoints with 403 (the
        # catalog one since 2026-08): the fake does too, so a regression
        # back to GET fails these tests the same way it fails in the field.
        if request.method != "POST":
            return httpx.Response(403)
        # keep_blank_values: the honeypot is sent empty and parse_qs would
        # otherwise drop it from the form the assertions inspect.
        form = parse_qs(request.content.decode(), keep_blank_values=True)
        if path.endswith("archivosSerie"):
            page = int(form["numPagina"][0])
            self.pages_requested.append(page)
            window = self.catalog[(page - 1) * self.page_size : page * self.page_size]
            entries = [(name, self.secs[name]) for name in window]
            return httpx.Response(200, text=_catalog_html(entries, len(self.catalog)))
        if path.endswith("preAutorizarDescarga"):
            self.events.append("authorize")
            self.tokens.append(form["recaptchaToken"][0])
            return httpx.Response(
                200,
                json={
                    "autorizado": self.autorizado,
                    "muestraLic": None,
                    "nuevaVentana": None,
                    "secuencialDescDir": None,
                    "textLicForm": None,
                },
            )
        if path.endswith("initDescargaDir"):
            sec = form["secuencial"][0]
            return httpx.Response(
                200,
                json={
                    "autorizado": None,
                    "muestraLic": self.muestra_lic,
                    "nuevaVentana": "N",
                    "secuencialDescDir": self.issued[sec],
                    "textLicForm": None,
                },
            )
        issued = form["secDescDirLA"][0]
        name = self.name_by_issued[issued]
        self.events.append("download")
        self.downloads.append(name)
        self.download_forms.append({key: values[0] for key, values in form.items()})
        return httpx.Response(200, content=self.files[name])

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self.handler))


def _source(fake: FakeCnig, cache_dir: Path, token: Callable[[], str] | None = None) -> CnigSource:
    if token is None:

        def fake_token() -> str:
            return "fake-recaptcha-token"

        token = fake_token
    return CnigSource(cache_dir, "EPSG:25830", client=fake.client(), throttle_s=0.0, token=token)


def _full_fake(tmp_path: Path, extra_catalog: list[str] | None = None) -> FakeCnig:
    files = {_tile_name(e, n): _tile_bytes(tmp_path, e, n) for e, n in TILES}
    catalog = (extra_catalog or []) + sorted(files)
    return FakeCnig(catalog, files)


def test_expected_tiles_mapping() -> None:
    assert expected_tiles(BBOX, BUFFER) == TILES


def test_expected_tiles_exact_km_edges_are_half_open() -> None:
    assert expected_tiles((342000.0, 4194000.0, 343000.0, 4195000.0), 0.0) == {(342, 4195)}


def test_expected_tiles_2km_series() -> None:
    assert expected_tiles((342100.0, 4194100.0, 343900.0, 4195900.0), 0.0, tile_km=2) == {
        (342, 4196)
    }


def test_parse_tile_name_hyphens_and_underscores() -> None:
    assert parse_tile_name("PNOA-2024-AND-343-4195-H30-NPC01.laz") == (343, 4195)
    assert parse_tile_name("PNOA_2020_AND-C_342-4196_ORT-CLA-IRC.laz") == (342, 4196)
    assert parse_tile_name("readme.txt") is None


def test_parse_tile_name_icgc_sheet_comes_back_by_its_nw_corner() -> None:
    # SW-corner naming: 430584 is x 430-431 km, y 4584-4585 km, the same
    # square the CNIG calls 430-4585. Off by one would shift a km north.
    assert parse_tile_name("lidar-territorial-v3r1-full1km430584-2021-2023.laz") == (430, 4585)
    assert parse_tile_name("PNOA-2021-CAT-430-4585-H31-NPC02.LAZ") == (430, 4585)


def test_bbox_polygon_wgs84_lonlat_order() -> None:
    import json

    geojson = json.loads(bbox_polygon_wgs84(BBOX, "EPSG:25830"))
    lon, lat = geojson["features"][0]["geometry"]["coordinates"][0][0]
    assert -5.0 < lon < -4.5  # Cordoba is at ~4.8 W...
    assert 37.5 < lat < 38.0  # ...and ~37.9 N; swapped axes would fail both


def test_own_client_does_not_send_the_library_user_agent() -> None:
    """The center drops ``python-httpx/...`` since 2026-12 before answering.

    Every other test injects a mock client, so this is the only guard on the
    client the driver opens for real.
    """
    with new_client() as client:
        agent = client.headers["User-Agent"]
    assert agent == USER_AGENT
    assert not agent.lower().startswith(("python-httpx", "curl"))


def test_downloads_and_selects_tiles(tmp_path: Path) -> None:
    fake = _full_fake(tmp_path)
    cache = tmp_path / "cache"
    files = _source(fake, cache).files_covering(BBOX, BUFFER)
    assert len(files) == 4
    assert sorted(fake.downloads) == sorted(_tile_name(e, n) for e, n in TILES)
    for path in files:
        assert path.parent == cache
        assert path.read_bytes()[:4] == b"LASF"


def test_pagination_reaches_later_pages(tmp_path: Path) -> None:
    # 22 decoy tiles far away fill page 1; the needed tiles sit on page 2.
    decoys = [_tile_name(600, 4600 + i) for i in range(22)]
    fake = _full_fake(tmp_path, extra_catalog=decoys)
    _source(fake, tmp_path / "cache").files_covering(BBOX, BUFFER)
    assert fake.pages_requested == [1, 2]


def test_cached_valid_file_not_redownloaded(tmp_path: Path) -> None:
    fake = _full_fake(tmp_path)
    cache = tmp_path / "cache"
    cache.mkdir()
    kept = _tile_name(341, 4194)
    (cache / kept).write_bytes(fake.files[kept])
    files = _source(fake, cache).files_covering(BBOX, BUFFER)
    assert len(files) == 4
    assert kept not in fake.downloads
    assert len(fake.downloads) == 3


def test_corrupt_cached_file_redownloaded(tmp_path: Path) -> None:
    fake = _full_fake(tmp_path)
    cache = tmp_path / "cache"
    cache.mkdir()
    corrupt = _tile_name(341, 4194)
    (cache / corrupt).write_bytes(b"<html>not a laz</html>")
    _source(fake, cache).files_covering(BBOX, BUFFER)
    assert corrupt in fake.downloads
    assert (cache / corrupt).read_bytes()[:4] == b"LASF"


def test_catalog_parse_failure_is_instructive(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>maintenance</html>")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    source = CnigSource(
        tmp_path / "cache", "EPSG:25830", client=client, throttle_s=0.0, token=lambda: "t"
    )
    with pytest.raises(CnigError, match="--lidar-dir"):
        source.files_covering(BBOX, BUFFER)


def test_download_not_lasf_fails_keeping_cache(tmp_path: Path) -> None:
    fake = _full_fake(tmp_path)
    # Downloads run in sorted tile-key order; poison the second one.
    poisoned = _tile_name(341, 4195)
    fake.files[poisoned] = b"<html>download limit reached</html>"
    cache = tmp_path / "cache"
    with pytest.raises(CnigError, match="rerunning resumes"):
        _source(fake, cache).files_covering(BBOX, BUFFER)
    first = _tile_name(341, 4194)
    assert (cache / first).read_bytes()[:4] == b"LASF"  # completed work survives
    assert not list(cache.glob("*.part"))  # no half-written leftovers


def test_download_403_says_the_form_or_the_user_agent_changed(tmp_path: Path) -> None:
    """A 403 on descargaDir after a successful authorization is no longer the token gate.

    The file was authorized moments ago with a fresh token, so the center
    refused the form itself: honeypot, nav_signature or the User-Agent. The
    generic "rerun to retry" message would send the operator into a loop
    that cannot succeed.
    """
    fake = _full_fake(tmp_path)

    def gated(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("descargaDir"):
            return httpx.Response(403)
        return fake.handler(request)

    client = httpx.Client(transport=httpx.MockTransport(gated))
    source = CnigSource(
        tmp_path / "cache", "EPSG:25830", client=client, throttle_s=0.0, token=lambda: "t"
    )
    with pytest.raises(CnigError, match="403 even after authorizing"):
        source.files_covering(BBOX, BUFFER)


def test_viewer_page_is_visited_before_any_gate_call(tmp_path: Path) -> None:
    """The run loads the viewer first, so the gate sees a normal session."""
    fake = _full_fake(tmp_path)
    _source(fake, tmp_path / "cache").files_covering(BBOX, BUFFER)
    assert fake.events[0] == "view"
    assert fake.events.count("authorize") == len(TILES)


def test_one_fresh_token_per_tile(tmp_path: Path) -> None:
    """The gate authorizes one file per token, as the viewer's click does."""
    fake = _full_fake(tmp_path)
    used: list[str] = []

    def token() -> str:
        used.append("token")
        return f"token-{len(used)}"

    _source(fake, tmp_path / "cache", token=token).files_covering(BBOX, BUFFER)
    assert fake.tokens == [f"token-{i}" for i in range(1, len(TILES) + 1)]


def test_download_form_posts_issued_id_and_human_fields(tmp_path: Path) -> None:
    """The viewer's own click flow: authorize, init, post what init issued.

    The fake's issued id differs from the catalog sec, and the form carries
    the empty honeypot and the human signature the page's onsubmit sets; a
    form posting the catalog sec or missing a field fails here.
    """
    fake = _full_fake(tmp_path)
    _source(fake, tmp_path / "cache").files_covering(BBOX, BUFFER)
    assert len(fake.download_forms) == len(TILES)
    for name, form in zip(fake.downloads, fake.download_forms, strict=True):
        sec = fake.secs[name]
        assert form["secDescDirLA"] == fake.issued[sec] != sec
        assert form["secuencial_descarga_bf0d0a19"] == ""
        assert form["nav_signature"] == "HUMAN_CONFIRMED"


def test_refused_token_fails_loudly(tmp_path: Path) -> None:
    fake = _full_fake(tmp_path)
    fake.autorizado = "N"
    with pytest.raises(CnigError, match="did not authorize"):
        _source(fake, tmp_path / "cache").files_covering(BBOX, BUFFER)


def test_license_modal_fails_loudly(tmp_path: Path) -> None:
    fake = _full_fake(tmp_path)
    fake.muestra_lic = "SI"
    with pytest.raises(CnigError, match="accepted by hand"):
        _source(fake, tmp_path / "cache").files_covering(BBOX, BUFFER)


def test_missing_extra_says_what_to_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No token injected and no cnig extra: instructions, not a bare ImportError."""
    fake = _full_fake(tmp_path)
    monkeypatch.setitem(sys.modules, "playwright", None)
    monkeypatch.setitem(sys.modules, "playwright.sync_api", None)
    source = CnigSource(tmp_path / "cache", "EPSG:25830", client=fake.client(), throttle_s=0.0)
    with pytest.raises(CnigError, match="cnig extra"):
        source.files_covering(BBOX, BUFFER)


def test_a_flaky_token_browser_is_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    """A browser that never reaches the viewer does not end the run at once.

    The 2026-12-14 download lost cordoba and lucena on their first tile: one
    navigation died on a network change, the other reached the page but its
    captcha script never came. Each failure closes the browser and is tried
    again; here the third attempt opens and the token comes back.
    """
    monkeypatch.setattr("shade_pipeline.cnig.time.sleep", lambda _seconds: None)
    source = PlaywrightTokenSource()
    opened = {"n": 0}

    class Page:
        def evaluate(self, _script: str, _args: list[str]) -> str:
            return "token-3"

    def flaky_open() -> Page:
        opened["n"] += 1
        if opened["n"] < 3:
            raise CnigError("the token browser did not reach the CNIG viewer (network changed)")
        return Page()

    monkeypatch.setattr(source, "_open", flaky_open)
    assert source.token() == "token-3"
    assert opened["n"] == 3


def test_a_missing_extra_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    """The extra being absent cannot heal by trying again: one attempt, loud.

    The retry exists for flaky networks and captcha scripts; a missing
    playwright install fails the same way every time, so token raises it on
    the spot instead of burning the attempts and their pauses.
    """
    monkeypatch.setattr("shade_pipeline.cnig.time.sleep", lambda _seconds: None)
    source = PlaywrightTokenSource()
    opened = {"n": 0}

    def missing_extra() -> None:
        opened["n"] += 1
        raise CnigError(_MISSING_EXTRA) from ImportError("No module named 'playwright'")

    monkeypatch.setattr(source, "_open", missing_extra)
    with pytest.raises(CnigError, match="cnig extra"):
        source.token()
    assert opened["n"] == 1


def test_missing_tile_raises_coverage_error(tmp_path: Path) -> None:
    fake = _full_fake(tmp_path)
    absent = _tile_name(342, 4195)
    fake.catalog.remove(absent)
    del fake.files[absent]
    with pytest.raises(CoverageError, match=r"PNOA-\*-342-4195-\*\.laz"):
        _source(fake, tmp_path / "cache").files_covering(BBOX, BUFFER)
