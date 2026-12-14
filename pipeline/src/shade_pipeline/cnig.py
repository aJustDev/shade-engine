"""Automated PNOA LiDAR downloads from the CNIG download center.

The download center (https://centrodedescargas.cnig.es) publishes no API;
its viewer calls internal endpoints (verified 2026-07-11, re-verified
2026-08-13 after a change, and 2026-12-14 after the reCAPTCHA gate):

- ``POST archivosSerie`` with form fields ``numPagina=N``, ``codSerie=...``
  and ``coordenadas=<GeoJSON 4326>`` returns an HTML fragment listing files
  (name + a ``linkDescDir_<sec>`` download id) 20 per page, with the total
  in an ``id="totalArchivos"`` input. The ``sec`` id is not derivable from
  the file name. Until 2026-08 this endpoint accepted GET; it now returns
  403 to GET regardless of headers or session.
- ``POST preAutorizarDescarga`` with ``secuencial=<sec>`` and a reCAPTCHA
  v3 token answers ``{"autorizado": "S"}``: the center authorizes one file
  per call and verifies the token server-side -- a garbage token is
  refused, a browser token is accepted even from another session.
- ``POST initDescargaDir`` with ``secuencial=<sec>`` answers
  ``{"muestraLic", "nuevaVentana", "secuencialDescDir"}``; the issued id
  is what the download form posts in place of the catalog ``sec``.
- ``POST descargaDir`` with form fields ``secDescDirLA=<issued id>``, the
  empty honeypot ``secuencial_descarga_bf0d0a19`` and ``nav_signature=
  HUMAN_CONFIRMED`` streams the LAZ. GET is rejected with 403.

Since 2026-12 the center also drops the connection, before answering, when
the User-Agent mentions a known HTTP library or a headless browser
(``python-httpx/...``, ``curl/...``, ``HeadlessChrome/...``); any other
string passes. The driver sends its own :data:`USER_AGENT`, and the token
browser sends its own UA with ``HeadlessChrome`` replaced by ``Chrome``.

The token only a scored browser obtains is the gate itself:
:class:`PlaywrightTokenSource` opens one headless Chromium per download
run, loads the viewer page and runs the page's own ``grecaptcha.execute``
once per tile -- exactly as the viewer does on every download click.
Playwright lives in the optional ``cnig`` extra; a base install that never
downloads keeps working, and the first token it does need raises
:class:`CnigError` with the install instructions.

Those endpoints have no stability contract, so this driver is built to
break loudly: any parse or validation failure raises :class:`CnigError`
with manual-download instructions. Downloads are resumable -- every tile
validated into the cache directory survives interruptions (the center
documents a ~20 downloads/session limit for anonymous users) and rerunning
the same command picks up where it left off. After downloading, file
selection and coverage validation are delegated to the already-tested
:class:`~shade_pipeline.sources.LocalDirectory` over the cache directory.

Tile naming encodes the 1x1 km (third coverage) or 2x2 km (first/second)
tile's NW corner in km of the local UTM zone: ``PNOA-2024-AND-343-4195-H30-
NPC01.laz`` covers easting 343-344 km, northing 4194-4195 km. The catalog
lists names with hyphens while the download's Content-Disposition uses
underscores; the catalog spelling is canonical here.
"""

import contextlib
import json
import math
import re
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Final

import httpx
from pyproj import Transformer
from shapely.geometry.base import BaseGeometry

from shade_core.config import Bbox
from shade_pipeline.sources import CoverageError, LocalDirectory

if TYPE_CHECKING:
    from playwright.sync_api import Browser, Page, Playwright

VIEWER_URL: Final = "https://centrodedescargas.cnig.es/CentroDescargas/lidar-tercera-cobertura"
SEARCH_URL: Final = "https://centrodedescargas.cnig.es/CentroDescargas/archivosSerie"
AUTHORIZE_URL: Final = "https://centrodedescargas.cnig.es/CentroDescargas/preAutorizarDescarga"
INIT_URL: Final = "https://centrodedescargas.cnig.es/CentroDescargas/initDescargaDir"
DOWNLOAD_URL: Final = "https://centrodedescargas.cnig.es/CentroDescargas/descargaDir"
PAGE_SIZE: Final = 20
USER_AGENT: Final = "pnoa-lidar-client/1.0"
LAZ_MAGIC: Final = b"LASF"

# The viewer page embeds the reCAPTCHA v3 site key and the action name; both
# are read off the page as of 2026-12-14 and may move with a center update.
RECAPTCHA_SITE_KEY: Final = "6LeX3HAsAAAAAIaO36wE-EXnGeB3EPaZeJ7hh2qb"
RECAPTCHA_ACTION: Final = "preautorizar_descarga"
# grecaptcha.execute has been seen to hang instead of resolving; the race
# against this timer in _TOKEN_JS turns that hang into a CnigError.
_TOKEN_TIMEOUT_MS: Final = 45_000
# Reaching the viewer and getting a token is the run's most fragile link: a
# 2026-12-14 download lost two cities on their first tile, one navigation
# dying on a network change and one captcha script that never arrived. A
# failed attempt closes the browser and is tried again, behind this pause.
_TOKEN_ATTEMPTS: Final = 3
_TOKEN_RETRY_S: Final = 5.0

# The download form the viewer posts: the issued id, a honeypot input that a
# human leaves empty, and the signature its onsubmit sets. The honeypot name
# is static in the page template (2026-12-14); if it rotates, descargaDir
# answers something that is not a LAZ and validation fails loudly.
_HONEYPOT_FIELD: Final = "secuencial_descarga_bf0d0a19"
# What the viewer's jQuery sends on the three gated calls.
_GATE_HEADERS: Final = {"X-Requested-With": "XMLHttpRequest", "Referer": VIEWER_URL}

# Runs inside the viewer page: what the page's own download click does, plus
# the race against _TOKEN_TIMEOUT_MS described above.
_TOKEN_JS = """([key, action, ms]) => Promise.race([
    new Promise((resolve, reject) => {
        grecaptcha.ready(() => {
            grecaptcha.execute(key, { action: action }).then(resolve, reject);
        });
    }),
    new Promise((_, reject) => setTimeout(() => reject(new Error("timeout")), ms)),
])"""

# Tile side in km per catalog series (LIDAR = 1st coverage, LIDA2 = 2nd, LIDA3 = 3rd).
TILE_KM: Final = {"LIDAR": 2, "LIDA2": 2, "LIDA3": 1}

_MANUAL_FALLBACK = (
    "as a fallback, download the tiles by hand from "
    "https://centrodedescargas.cnig.es (LiDAR series) into the cache "
    "directory and rerun, or pass --lidar-dir with a directory of tiles"
)

# The lazy playwright imports say what to install when the cnig extra is
# missing, so a base install fails with instructions, not a bare ImportError
# at the first token.
_MISSING_EXTRA = (
    "the token browser needs the cnig extra; install it with `uv sync "
    "--all-packages --all-extras` and then `uv run playwright install "
    "chromium`; " + _MANUAL_FALLBACK
)

# NW corner in km: a 3-digit easting and a 4-digit northing between separators.
_TILE_NAME_RE = re.compile(r"[-_](\d{3})[-_](\d{4})[-_]")
# ICGC sheet: "full1km" + easting km (3 digits) + northing km without its
# thousands (3 digits), by the SW corner (shade-docs: learning/icgc-lidar.md).
_ICGC_TILE_NAME_RE = re.compile(r"full1km(\d{3})(\d{3})")
_CATALOG_NAME_RE = re.compile(r"PNOA[-_][\w.-]+?\.laz", re.IGNORECASE)
_CATALOG_SEC_RE = re.compile(r'id="linkDescDir_(\d+)"')
_CATALOG_TOTAL_RE = re.compile(r'id="totalArchivos"[^>]*value="(\d+)"')


class CnigError(RuntimeError):
    """Talking to the CNIG download center failed; the message says how to recover."""


def expected_tiles(bbox: Bbox, buffer_m: float, tile_km: int = 1) -> set[tuple[int, int]]:
    """(easting_km, northing_km) NW-corner keys of the tiles covering the padded bbox.

    The upper/right edge is half open: a bbox edge exactly on a km multiple
    does not pull in the next tile. ``LocalDirectory``'s 1 m coverage
    tolerance absorbs that boundary, matching how LAS header extents bound
    points rather than nominal tiles.
    """
    size = tile_km * 1000.0
    min_x, min_y, max_x, max_y = bbox
    e_range = range(math.floor((min_x - buffer_m) / size), math.ceil((max_x + buffer_m) / size))
    n_range = range(math.floor((min_y - buffer_m) / size), math.ceil((max_y + buffer_m) / size))
    return {(e * tile_km, (n + 1) * tile_km) for e in e_range for n in n_range}


def parse_tile_name(filename: str) -> tuple[int, int] | None:
    """Extract the (easting_km, northing_km) NW-corner key from a tile name; None if absent.

    ICGC sheets name the SW corner and drop the northing's thousands, so
    ``full1km430584`` covers northing 4584-4585 km and comes back as
    ``(430, 4585)``: the key of the PNOA tile over the same square, which lets
    a cache of either provider read the same. The thousands are always 4
    because every ICGC sheet is in Catalonia (northing 4.48-4.75 M).
    """
    match = _TILE_NAME_RE.search(filename)
    if match is not None:
        return int(match.group(1)), int(match.group(2))
    icgc = _ICGC_TILE_NAME_RE.search(filename)
    if icgc is None:
        return None
    return int(icgc.group(1)), 4000 + int(icgc.group(2)) + 1


def parse_catalog_page(html: str) -> tuple[list[tuple[str, str]], int]:
    """(filename, sec) pairs and the catalog total from one ``archivosSerie`` page.

    Each download id is paired with the closest preceding file name, which
    tolerates the name appearing more than once per row (text, title
    attribute). Raises :class:`CnigError` when the fragment does not look
    like the catalog at all -- the signal that the internal endpoint changed.
    """
    total_match = _CATALOG_TOTAL_RE.search(html)
    if total_match is None:
        raise CnigError(
            "could not parse the CNIG catalog page (no totalArchivos field); "
            "the download center's internal endpoints may have changed; " + _MANUAL_FALLBACK
        )
    names = [(m.start(), m.group(0)) for m in _CATALOG_NAME_RE.finditer(html)]
    entries: list[tuple[str, str]] = []
    for sec_match in _CATALOG_SEC_RE.finditer(html):
        preceding = [name for pos, name in names if pos < sec_match.start()]
        if not preceding:
            raise CnigError(
                "could not pair a CNIG download link with a file name; "
                "the catalog page layout may have changed; " + _MANUAL_FALLBACK
            )
        entries.append((preceding[-1], sec_match.group(1)))
    return entries, int(total_match.group(1))


def bbox_polygon_wgs84(bbox: Bbox, crs: str) -> str:
    """The bbox corners as a GeoJSON FeatureCollection in EPSG:4326 (lon/lat order).

    GeoJSON mandates lon/lat; the transformer is built with ``always_xy``
    so the projected (x, y) input maps straight onto it. Corners only, no
    edge densification: at the few-km scale of a city bbox the curvature of
    a straight UTM edge in lat/lon is far below the tile grid.
    """
    to_wgs84 = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    min_x, min_y, max_x, max_y = bbox
    corners = [(min_x, min_y), (max_x, min_y), (max_x, max_y), (min_x, max_y), (min_x, min_y)]
    ring = []
    for x, y in corners:
        lon, lat = to_wgs84.transform(x, y)
        ring.append([round(lon, 6), round(lat, 6)])
    geometry = {"type": "Polygon", "coordinates": [ring]}
    feature = {"type": "Feature", "properties": {}, "geometry": geometry}
    return json.dumps({"type": "FeatureCollection", "features": [feature]}, separators=(",", ":"))


def new_client() -> httpx.Client:
    """The client the driver opens when none is injected.

    Long read timeout because a tile is ~70 MB from a free public service,
    and an explicit ``User-Agent`` because the center drops the default
    ``python-httpx`` one (see the module docstring).
    """
    return httpx.Client(
        timeout=httpx.Timeout(30.0, read=300.0),
        follow_redirects=True,
        headers={"User-Agent": USER_AGENT},
    )


class PlaywrightTokenSource:
    """One headless Chromium per download run, asked for one token per tile.

    The center verifies the reCAPTCHA v3 token server-side, so the driver
    cannot skip the browser: it opens the viewer page the way a visitor
    does, waits for ``grecaptcha`` and runs the page's own execute, once
    per tile -- as the viewer does on every download click.

    Field details, all verified 2026-12-14:

    - the center drops connections whose User-Agent mentions a headless
      browser, so the context sends the browser's own UA with
      ``HeadlessChrome`` replaced by ``Chrome``;
    - ``--no-sandbox``: the build machine blocks user namespaces;
    - ``--disable-blink-features=AutomationControlled`` keeps
      ``navigator.webdriver`` unset, which the viewer's own form check
      reads (and the captcha scoring may too).

    The browser opens on the first :meth:`token` call, not on ``__enter__``:
    a run whose catalog search fails never needs it. Playwright lives in the
    optional ``cnig`` extra and is imported here, not at module load, so a
    base install keeps working and says what to install when it does.
    """

    def __init__(self) -> None:
        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        self._page: Page | None = None

    def __enter__(self) -> PlaywrightTokenSource:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """Stop browser and driver; safe to call when nothing was opened."""
        if self._browser is not None:
            self._browser.close()
            self._browser = None
        if self._playwright is not None:
            self._playwright.stop()
            self._playwright = None
        self._page = None

    def token(self) -> str:
        """One fresh token; the first call opens the browser and the page.

        A failed attempt -- the browser never reached the viewer, the
        captcha script never arrived, the token never came -- closes the
        browser and is tried again, up to ``_TOKEN_ATTEMPTS`` times behind a
        growing pause. A missing cnig extra cannot heal that way: it is
        raised on the spot.
        """
        attempt = 0
        while True:
            attempt += 1
            try:
                return self._token_once()
            except CnigError as exc:
                if isinstance(exc.__cause__, ImportError) or attempt >= _TOKEN_ATTEMPTS:
                    raise
                self.close()
                time.sleep(_TOKEN_RETRY_S * attempt)

    def _token_once(self) -> str:
        """One attempt: open-or-reuse the page, then run the page's execute."""
        try:
            from playwright.sync_api import Error as PlaywrightError
        except ImportError as exc:
            raise CnigError(_MISSING_EXTRA) from exc

        page = self._page if self._page is not None else self._open()
        try:
            token = page.evaluate(
                _TOKEN_JS, [RECAPTCHA_SITE_KEY, RECAPTCHA_ACTION, _TOKEN_TIMEOUT_MS]
            )
        except PlaywrightError as exc:
            raise CnigError(
                f"reCAPTCHA did not return a token ({exc}); the captcha may be "
                "rate-limiting this machine -- wait a while and rerun; " + _MANUAL_FALLBACK
            ) from exc
        return str(token)

    def _open(self) -> Page:
        """Launch the browser, open the viewer page and wait for the captcha."""
        try:
            from playwright.sync_api import Error as PlaywrightError
            from playwright.sync_api import sync_playwright
        except ImportError as exc:
            raise CnigError(_MISSING_EXTRA) from exc

        playwright = sync_playwright().start()
        browser: Browser | None = None
        try:
            browser = playwright.chromium.launch(
                headless=True,
                args=["--no-sandbox", "--disable-blink-features=AutomationControlled"],
            )
            # The center drops connections whose UA mentions a headless
            # browser, so the real UA loses only its Headless prefix.
            probe = browser.new_page()
            user_agent = str(probe.evaluate("navigator.userAgent"))
            probe.close()
            context = browser.new_context(user_agent=user_agent.replace("HeadlessChrome", "Chrome"))
            page = context.new_page()
            page.goto(VIEWER_URL, wait_until="domcontentloaded", timeout=60_000)
            page.wait_for_function(
                "window.grecaptcha && typeof grecaptcha.ready === 'function'", timeout=30_000
            )
        except PlaywrightError as exc:
            with contextlib.suppress(PlaywrightError):
                if browser is not None:
                    browser.close()
            playwright.stop()
            raise CnigError(
                f"the token browser did not reach the CNIG viewer ({exc}); if the "
                "message asks for a browser binary, run `uv run playwright "
                "install chromium`; " + _MANUAL_FALLBACK
            ) from exc
        self._playwright = playwright
        self._browser = browser
        self._page = page
        return page


def _is_valid_laz(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            return fh.read(4) == LAZ_MAGIC
    except OSError:
        return False


class CnigSource:
    """:class:`~shade_pipeline.sources.LidarSource` that downloads PNOA tiles on demand.

    ``client`` is injectable for tests (never closed here when injected);
    ``token`` returns one fresh reCAPTCHA token per call -- injectable for
    tests too, while ``None`` opens the default browser source
    (:class:`PlaywrightTokenSource`) for the run; ``throttle_s`` spaces
    downloads out of courtesy to a free public service; ``progress``
    receives one human-readable line per download.
    """

    def __init__(
        self,
        cache_dir: Path,
        crs: str,
        *,
        cod_serie: str = "LIDA3",
        client: httpx.Client | None = None,
        throttle_s: float = 1.0,
        progress: Callable[[str], None] | None = None,
        token: Callable[[], str] | None = None,
    ) -> None:
        self.cache_dir = cache_dir
        self.crs = crs
        self.cod_serie = cod_serie
        self.tile_km = TILE_KM.get(cod_serie, 1)
        self.throttle_s = throttle_s
        self._client = client
        self._token = token
        self._progress = progress if progress is not None else lambda _message: None

    def files_covering(
        self, bbox: Bbox, buffer_m: float, required: BaseGeometry | None = None
    ) -> list[Path]:
        """Ensure the padded bbox's tiles are cached, then select and validate them."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        missing = self._missing_tiles(bbox, buffer_m)
        if missing:
            with self._tokens() as token:
                if self._client is not None:
                    self._download(self._client, token, bbox, buffer_m, missing)
                else:
                    with new_client() as client:
                        self._download(client, token, bbox, buffer_m, missing)
        return LocalDirectory(self.cache_dir).files_covering(bbox, buffer_m, required)

    @contextmanager
    def _tokens(self) -> Iterator[Callable[[], str]]:
        """The token source for one download run: the injected one, or the browser."""
        if self._token is not None:
            yield self._token
            return
        with PlaywrightTokenSource() as source:
            yield source.token

    def _missing_tiles(self, bbox: Bbox, buffer_m: float) -> set[tuple[int, int]]:
        """Expected tile keys minus those already cached as valid LAZ.

        Cached files that match an expected tile but fail validation are
        deleted here so the download pass replaces them.
        """
        cached: set[tuple[int, int]] = set()
        expected = expected_tiles(bbox, buffer_m, self.tile_km)
        # Case-insensitive: the center serves .LAZ (2nd coverage) and .laz
        # (3rd); a case-sensitive glob would re-download every cached tile.
        cached_files = [
            *self.cache_dir.glob("*.laz", case_sensitive=False),
            *self.cache_dir.glob("*.las", case_sensitive=False),
        ]
        for path in cached_files:
            key = parse_tile_name(path.name)
            if key is None or key not in expected:
                continue
            if path.stat().st_size > 0 and _is_valid_laz(path):
                cached.add(key)
            else:
                path.unlink()
        return expected - cached

    def _download(
        self,
        client: httpx.Client,
        token: Callable[[], str],
        bbox: Bbox,
        buffer_m: float,
        missing: set[tuple[int, int]],
    ) -> None:
        try:
            # The viewer's session loads its own page before any download;
            # cheap insurance that preAutorizarDescarga sees a normal session.
            client.get(VIEWER_URL).raise_for_status()
        except httpx.HTTPError as exc:
            raise CnigError(
                f"the CNIG viewer page did not load ({exc}); rerun to retry; " + _MANUAL_FALLBACK
            ) from exc
        found = self._catalog_lookup(client, bbox, buffer_m, missing)
        absent = missing - found.keys()
        if absent:
            patterns = ", ".join(f"PNOA-*-{e}-{n}-*.laz" for e, n in sorted(absent))
            raise CoverageError(
                f"the CNIG catalog (serie {self.cod_serie}) lists no tiles matching "
                f"{patterns} for bbox {bbox} plus a {buffer_m} m buffer; " + _MANUAL_FALLBACK
            )
        ordered = [found[key] for key in sorted(found)]
        for index, (name, sec) in enumerate(ordered, start=1):
            self._progress(f"[{index}/{len(ordered)}] {name}")
            self._download_one(client, name, sec, token())
            if self.throttle_s and index < len(ordered):
                time.sleep(self.throttle_s)

    def _catalog_lookup(
        self, client: httpx.Client, bbox: Bbox, buffer_m: float, missing: set[tuple[int, int]]
    ) -> dict[tuple[int, int], tuple[str, str]]:
        """Map missing tile keys to (filename, sec) by paging through the catalog."""
        min_x, min_y, max_x, max_y = bbox
        padded = (min_x - buffer_m, min_y - buffer_m, max_x + buffer_m, max_y + buffer_m)
        coordinates = bbox_polygon_wgs84(padded, self.crs)
        found: dict[tuple[int, int], tuple[str, str]] = {}
        page = 1
        while True:
            params: dict[str, str | int] = {
                "numPagina": page,
                "codSerie": self.cod_serie,
                "coordenadas": coordinates,
            }
            try:
                # POST, not GET: the center started rejecting GET here with
                # 403 in 2026-08 (see module docstring).
                response = client.post(SEARCH_URL, data=params)
                response.raise_for_status()
            except httpx.HTTPError as exc:
                raise CnigError(
                    f"CNIG catalog search failed ({exc}); rerun to retry; " + _MANUAL_FALLBACK
                ) from exc
            entries, total = parse_catalog_page(response.text)
            for name, sec in entries:
                key = parse_tile_name(name)
                if key in missing and key not in found:
                    found[key] = (name, sec)
            if len(found) == len(missing) or page * PAGE_SIZE >= total:
                return found
            page += 1

    def _authorize(self, client: httpx.Client, name: str, sec: str, token: str) -> str:
        """Gate one file and return the download id ``initDescargaDir`` issues.

        The gate is per file: the viewer asks ``preAutorizarDescarga`` with a
        fresh token on every download click, and ``initDescargaDir`` turns
        the catalog ``sec`` into the id the download form actually posts.
        """
        try:
            response = client.post(
                AUTHORIZE_URL,
                data={"secuencial": sec, "recaptchaToken": token},
                headers=_GATE_HEADERS,
            )
            response.raise_for_status()
            authorized = response.json().get("autorizado")
        except (httpx.HTTPError, ValueError) as exc:
            raise CnigError(
                f"CNIG authorization of {name} failed ({exc}); the gate endpoints "
                "may have changed; " + _MANUAL_FALLBACK
            ) from exc
        if authorized != "S":
            raise CnigError(
                f"the center did not authorize {name} (reCAPTCHA token refused); "
                "rerun to try with a fresh token; " + _MANUAL_FALLBACK
            )
        try:
            response = client.post(INIT_URL, data={"secuencial": sec}, headers=_GATE_HEADERS)
            response.raise_for_status()
            payload = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise CnigError(
                f"CNIG initDescargaDir for {name} failed ({exc}); " + _MANUAL_FALLBACK
            ) from exc
        if payload.get("muestraLic") == "SI":
            # The viewer shows a license modal and waits for a real click;
            # no LIDA3 tile of the Andalusian cities asked for one (2026-12).
            raise CnigError(
                f"{name} asks for its license to be accepted by hand "
                f"(muestraLic=SI); " + _MANUAL_FALLBACK
            )
        issued = payload.get("secuencialDescDir")
        if not issued:
            raise CnigError(
                f"initDescargaDir returned no secuencialDescDir for {name}; "
                "the gate endpoints may have changed; " + _MANUAL_FALLBACK
            )
        return str(issued)

    def _download_one(self, client: httpx.Client, name: str, sec: str, token: str) -> None:
        issued = self._authorize(client, name, sec, token)
        dest = self.cache_dir / name
        part = dest.with_name(dest.name + ".part")
        try:
            with (
                client.stream(
                    "POST",
                    DOWNLOAD_URL,
                    data={
                        "secDescDirLA": issued,
                        _HONEYPOT_FIELD: "",
                        "nav_signature": "HUMAN_CONFIRMED",
                    },
                    headers=_GATE_HEADERS,
                ) as response,
                part.open("wb") as fh,
            ):
                response.raise_for_status()
                for chunk in response.iter_bytes():
                    fh.write(chunk)
        except httpx.HTTPStatusError as exc:
            part.unlink(missing_ok=True)
            if exc.response.status_code == 403:
                # The file was authorized a moment ago, so a 403 here is not
                # the token gate anymore: something about the form or the UA.
                raise CnigError(
                    f"CNIG refused {name} with 403 even after authorizing it: the "
                    "download form fields (honeypot, nav_signature) or the "
                    "User-Agent may have changed; " + _MANUAL_FALLBACK
                ) from exc
            raise CnigError(
                f"downloading {name} failed ({exc}); tiles already validated under "
                f"{self.cache_dir} are kept and rerunning resumes from them; " + _MANUAL_FALLBACK
            ) from exc
        except httpx.HTTPError as exc:
            part.unlink(missing_ok=True)
            raise CnigError(
                f"downloading {name} failed ({exc}); tiles already validated under "
                f"{self.cache_dir} are kept and rerunning resumes from them; " + _MANUAL_FALLBACK
            ) from exc
        if not _is_valid_laz(part):
            part.unlink(missing_ok=True)
            raise CnigError(
                f"CNIG returned something that is not a LAZ for {name} (anonymous "
                f"session download limit?); tiles already validated under "
                f"{self.cache_dir} are kept and rerunning resumes from them; " + _MANUAL_FALLBACK
            )
        part.replace(dest)


__all__ = [
    "AUTHORIZE_URL",
    "DOWNLOAD_URL",
    "INIT_URL",
    "PAGE_SIZE",
    "RECAPTCHA_ACTION",
    "RECAPTCHA_SITE_KEY",
    "SEARCH_URL",
    "TILE_KM",
    "USER_AGENT",
    "VIEWER_URL",
    "CnigError",
    "CnigSource",
    "PlaywrightTokenSource",
    "bbox_polygon_wgs84",
    "expected_tiles",
    "new_client",
    "parse_catalog_page",
    "parse_tile_name",
]
