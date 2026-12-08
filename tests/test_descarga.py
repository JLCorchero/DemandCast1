"""Pruebas de descarga segura y atómica de artefactos privados."""

import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import build_opener

import pytest

from demandcast.api import descarga
from demandcast.api.descarga import ensure_artifacts

TOKEN = "hf_secreto_de_prueba"
REPO_ID = "cuenta/modelo"
REVISION = "abc123"


class _FakeOpener:
    def __init__(self, responses: dict[str, bytes | Exception]) -> None:
        self.responses = responses
        self.requests = []

    def open(self, request, timeout=None):
        self.requests.append((request, timeout))
        response = self.responses[request.full_url]
        if isinstance(response, Exception):
            raise response
        return _Response(response)


class _Response:
    def __init__(self, content: bytes) -> None:
        self.content = content

    def read(self) -> bytes:
        return self.content

    def __enter__(self):
        return self

    def __exit__(self, *exc_info) -> None:
        return None


def _tree(files: list[dict]) -> bytes:
    return json.dumps(files).encode("utf-8")


def _tree_url(revision: str = REVISION) -> str:
    return f"https://huggingface.co/api/models/{REPO_ID}/tree/{revision}"


def _file_url(path: str, revision: str = REVISION) -> str:
    return f"https://huggingface.co/{REPO_ID}/resolve/{revision}/{path}"


def _three_file_tree() -> list[dict]:
    return [
        {"type": "file", "path": "z-model.txt"},
        {"type": "file", "path": "a/config.json"},
        {"type": "file", "path": "b/weights.bin"},
        {"type": "directory", "path": "a"},
        {"type": "file", "path": ".gitattributes"},
        {"type": "file", "path": "README.md"},
    ]


def _three_file_opener() -> _FakeOpener:
    return _FakeOpener(
        {
            _tree_url(): _tree(_three_file_tree()),
            _file_url("z-model.txt"): b"modelo",
            _file_url("a/config.json"): b'{"version": 2}',
            _file_url("b/weights.bin"): b"pesos\x00",
        }
    )


def test_descarga_tres_ficheros_anidados_contenido_y_rutas_ordenadas(tmp_path: Path) -> None:
    opener = _three_file_opener()

    downloaded = ensure_artifacts(tmp_path, REPO_ID, REVISION, TOKEN, opener=opener)

    assert downloaded == ["a/config.json", "b/weights.bin", "z-model.txt"]
    assert (tmp_path / "a/config.json").read_bytes() == b'{"version": 2}'
    assert (tmp_path / "b/weights.bin").read_bytes() == b"pesos\x00"
    assert (tmp_path / "z-model.txt").read_bytes() == b"modelo"
    assert not (tmp_path / ".gitattributes").exists()
    assert not (tmp_path / "README.md").exists()


def test_fichero_existente_no_se_pide_ni_se_sobrescribe(tmp_path: Path) -> None:
    existing = tmp_path / "z-model.txt"
    existing.write_bytes(b"local")
    opener = _three_file_opener()

    downloaded = ensure_artifacts(tmp_path, REPO_ID, REVISION, TOKEN, opener=opener)

    assert downloaded == ["a/config.json", "b/weights.bin"]
    assert existing.read_bytes() == b"local"
    assert _file_url("z-model.txt") not in [request.full_url for request, _ in opener.requests]


def test_solicitudes_llevan_token_timeout_y_revision(tmp_path: Path) -> None:
    opener = _three_file_opener()

    ensure_artifacts(tmp_path, REPO_ID, REVISION, TOKEN, opener=opener)

    assert len(opener.requests) == 4
    for request, timeout in opener.requests:
        assert request.full_url.startswith("https://huggingface.co/")
        assert REVISION in request.full_url
        assert request.get_header("Authorization") == f"Bearer {TOKEN}"
        assert timeout is not None and timeout > 0


@contextmanager
def _local_server(handler):
    server = HTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def _handler(get_response):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            status, headers, body = get_response(self)
            self.send_response(status)
            for name, value in headers.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args) -> None:
            return None

    return Handler


def test_redireccion_de_lfs_no_reenvia_token_e_ignora_metadatos(
    tmp_path: Path, monkeypatch
) -> None:
    destination_headers = []
    hub_requests = []

    def destination_response(_request):
        destination_headers.append(_request.headers.get("Authorization"))
        return 200, {}, b"pesos-lfs"

    with _local_server(_handler(destination_response)) as destination_url:

        def hub_response(request):
            hub_requests.append((request.path, request.headers.get("Authorization")))
            if request.path.startswith("/api/models/"):
                body = _tree(
                    [
                        {"type": "file", "path": "model.bin"},
                        {"type": "file", "path": ".gitattributes"},
                        {"type": "file", "path": "README.md"},
                        {"type": "directory", "path": "subdir"},
                    ]
                )
                return 200, {"Content-Type": "application/json"}, body
            if request.path.endswith("/resolve/main/model.bin"):
                return 302, {"Location": f"{destination_url}/lfs/model.bin"}, b""
            raise AssertionError(f"Ruta local inesperada: {request.path}")

        with _local_server(_handler(hub_response)) as hub_url:
            monkeypatch.setattr(descarga, "_HUGGINGFACE_BASE_URL", hub_url)
            opener = build_opener()

            downloaded = ensure_artifacts(tmp_path, REPO_ID, "main", TOKEN, opener=opener)

    assert downloaded == ["model.bin"]
    assert (tmp_path / "model.bin").read_bytes() == b"pesos-lfs"
    assert destination_headers == [None]
    assert len(hub_requests) == 2
    assert hub_requests[0][0].endswith("/tree/main")
    assert hub_requests[1][0].endswith("/resolve/main/model.bin")
    assert all(header == f"Bearer {TOKEN}" for _, header in hub_requests)


@pytest.mark.parametrize(
    "failure",
    [
        HTTPError(_file_url("a/config.json"), 401, "no autorizado", {}, None),
        HTTPError(_file_url("a/config.json"), 403, "prohibido", {}, None),
        HTTPError(_file_url("a/config.json"), 404, "no encontrado", {}, None),
        URLError("conexión interrumpida"),
    ],
    ids=["401", "403", "404", "red"],
)
def test_error_no_expone_token_ni_deja_archivos_parciales(
    tmp_path: Path, caplog, failure: Exception
) -> None:
    opener = _FakeOpener(
        {
            _tree_url(): _tree([{"type": "file", "path": "a/config.json"}]),
            _file_url("a/config.json"): failure,
        }
    )

    with pytest.raises(RuntimeError) as error:
        ensure_artifacts(tmp_path, REPO_ID, REVISION, TOKEN, opener=opener)

    assert "cuenta/modelo" in str(error.value)
    assert "a/config.json" in str(error.value)
    assert TOKEN not in str(error.value)
    assert TOKEN not in caplog.text
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("token", [None, ""], ids=["ninguno", "vacío"])
def test_token_ausente_falla_antes_de_cualquier_peticion(tmp_path: Path, token) -> None:
    opener = _FakeOpener({})

    with pytest.raises(RuntimeError, match="token"):
        ensure_artifacts(tmp_path, REPO_ID, REVISION, token, opener=opener)

    assert opener.requests == []


@pytest.mark.parametrize("relative", [True, False], ids=["relativa", "absoluta"])
def test_ruta_que_sale_del_directorio_se_rechaza(tmp_path: Path, relative: bool) -> None:
    filename = f"{tmp_path.name}-escape.bin"
    path = f"../{filename}" if relative else str(tmp_path.parent / filename)
    opener = _FakeOpener({_tree_url(): _tree([{"type": "file", "path": path}])})
    outside = tmp_path.parent / filename

    with pytest.raises(RuntimeError, match="ruta"):
        ensure_artifacts(tmp_path, REPO_ID, REVISION, TOKEN, opener=opener)

    assert not outside.exists()
    assert len(opener.requests) == 1


def test_arbol_vacio_falla_con_error_en_espanol(tmp_path: Path) -> None:
    opener = _FakeOpener({_tree_url(): _tree([])})

    with pytest.raises(RuntimeError, match="artefactos"):
        ensure_artifacts(tmp_path, REPO_ID, REVISION, TOKEN, opener=opener)
