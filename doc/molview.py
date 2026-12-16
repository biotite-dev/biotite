"""
Display of :class:`biotite.interface.molviewspec.MolView` objects as interactive
*Mol** canvas in the documentation.
"""

__author__ = "Patrick Kunzmann"
__all__ = [
    "download_molstar",
    "embed_molview",
    "render_png",
    "resolve_static_path",
]

import atexit
import base64
import hashlib
import html
import json
import os
import queue
import threading
from collections.abc import Callable
from concurrent.futures import Future
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar
import requests

if TYPE_CHECKING:
    from playwright.sync_api import Page
    from sphinx.application import Sphinx
    from biotite.interface.molviewspec import MolView

_T = TypeVar("_T")

_MOLSTAR_VERSION = "5.13.1"

_STATIC_DIR = Path(__file__).parent / "static"
_MOLSTAR_URL = "https://cdn.jsdelivr.net/npm/molstar@{version}/{path}"
# Maps the file name to the path in the 'molstar' NPM package and the SHA-256 digest
_MOLSTAR_FILES = {
    "molstar.js": (
        "build/viewer/molstar.js",
        "4fc6493c2471db8834dcc391151b344d7017e4eb8a4eb76c152be5f9dbd23874",
    ),
    "molstar.css": (
        "build/viewer/molstar.css",
        "22fbf73b75c11ef57687d08437c95dbfe8430ea895264f6da2b9b01e28bacc49",
    ),
    "LICENSE": (
        "LICENSE",
        "aa42900c6ea7bfcf22d25a4c369025e01a526c66501fd9193f9a8aecee7a0753",
    ),
}
_IMAGE_SIZE = (1280, 960)
# The illustrative style from the Mol* viewer
_POSTPROCESSING = {
    "enable_outline": True,
    "outline_params": {
        "scale": 1,
        "color": 0x000000,
        "threshold": 0.33,
        "includeTransparent": True,
    },
    "enable_ssao": True,
    "ssao_params": {
        "multiScale": {"name": "off", "params": {}},
        "radius": 5,
        "bias": 0.8,
        "blurKernelSize": 15,
        "blurDepthBias": 0.5,
        "samples": 32,
        "resolutionScale": 1,
        "color": 0x000000,
        "transparentThreshold": 0.4,
    },
    "enable_shadow": False,
}

# Replaced by the path to the '_static' directory, when a page is written
_STATIC_PLACEHOLDER = "BIOTITE_MOLVIEW_STATIC/"

_page: "Page | None" = None
_browser_thread: threading.Thread | None = None
_browser_tasks: "queue.Queue[tuple[Callable[[], Any], Future[Any]]]" = queue.Queue()


def download_molstar(directory: str | os.PathLike[str]) -> None:
    """
    Download the pinned version of the *Mol** viewer into the given directory.

    Parameters
    ----------
    directory : path-like
        The directory to download the files to.
        Files that are already present are not downloaded again.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for file_name, (path, digest) in _MOLSTAR_FILES.items():
        file_path = directory / file_name
        if (
            file_path.exists()
            and hashlib.sha256(file_path.read_bytes()).hexdigest() == digest
        ):
            continue
        response = requests.get(
            _MOLSTAR_URL.format(version=_MOLSTAR_VERSION, path=path), timeout=60
        )
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != digest:
            raise ValueError(f"'{file_name}' of Mol* has an unexpected checksum")
        file_path.write_bytes(response.content)


def _illustrative(state: dict[str, Any]) -> None:
    """
    Apply the *illustrative* style of *Mol** to a *MolViewSpec* state.

    This uses *Mol** specific extensions of the *MolViewSpec* format.

    Parameters
    ----------
    state : dict
        The *MolViewSpec* state.
        It is modified in-place.
    """
    for root in _roots(state):
        _ignore_light(root)
        for child in root["children"]:
            if child["kind"] == "canvas":
                canvas = child
                break
        else:
            canvas = {"kind": "canvas", "params": {"background_color": "white"}}
            root["children"].append(canvas)
        canvas.setdefault("custom", {})["molstar_postprocessing"] = _POSTPROCESSING


def embed_molview(view: "MolView") -> tuple[str, str, Path]:
    """
    Write the given view in the illustrative style into a file, from which the
    *Mol** canvas in the documentation is created.

    The view is also rendered into an image, which is displayed until the canvas is
    ready, or permanently, if the browser of the reader cannot create the canvas.

    Parameters
    ----------
    view : MolView
        The view to be displayed.

    Returns
    -------
    element : str
        The HTML element that shows the view.
    mvsj : str
        The *MolViewSpec* state as JSON string.
    image_path : Path
        The path to the image of the view.

    Notes
    -----
    If the view does not define the size of the visible region, the canvas moves the
    camera, so that the structure fills the canvas.

    The path to the image in the HTML element contains a placeholder, which is
    replaced by :func:`resolve_static_path()`.
    """
    state = view.serialize(compress=True)
    _illustrative(state)
    # The timestamp is omitted to make the build reproducible
    state["metadata"]["timestamp"] = ""
    mvsj = json.dumps(state, separators=(",", ":"))
    name = hashlib.sha256(mvsj.encode()).hexdigest()[:16]
    directory = _STATIC_DIR / "molview"
    directory.mkdir(parents=True, exist_ok=True)
    # The state is wrapped into a script instead of being written as plain JSON file,
    # as scripts can also be loaded, if the documentation is opened from the local
    # file system, where browsers forbid fetching other files
    (directory / f"{name}.js").write_text(
        f"window.biotiteMolView.register({json.dumps(name)}, {json.dumps(mvsj)});"
    )
    fit = _is_camera_adjustable(view)
    image_path = directory / f"{name}.png"
    if not image_path.exists():
        image_path.write_bytes(render_png(mvsj, fit))
    title = view.title or view.snapshots[0].title or view.snapshots[0].name
    element = (
        f'<div class="molview" data-mvs="{name}" data-fit="{str(fit).lower()}">'
        f'<img src="{_STATIC_PLACEHOLDER}molview/{image_path.name}" '
        f'alt="{html.escape(f"Molecular view of {title}")}">'
        "</div>"
    )
    return element, mvsj, image_path


def resolve_static_path(
    app: "Sphinx",
    pagename: str,
    templatename: str,
    context: dict[str, Any],
    doctree: Any,
) -> None:
    """
    Handler for the ``html-page-context`` event of *Sphinx*:
    Let the images created by :func:`embed_molview()` point to the ``_static``
    directory, whose relative path depends on the location of the page.

    Parameters
    ----------
    app : Sphinx
        The *Sphinx* application.
    pagename : str
        The name of the page.
    templatename : str
        The name of the template the page is rendered with.
    context : dict
        The template context.
        Its ``'body'`` is modified in-place.
    doctree : document or None
        The doctree of the page.
    """
    if "body" in context:
        context["body"] = context["body"].replace(
            _STATIC_PLACEHOLDER, context["pathto"]("_static/", 1)
        )


def render_png(
    mvsj: str, fit: bool = True, size: tuple[int, int] = _IMAGE_SIZE
) -> bytes:
    """
    Render a *MolViewSpec* state into an image using *Mol** in a headless browser.

    Parameters
    ----------
    mvsj : str
        The *MolViewSpec* state as JSON string.
    fit : bool, optional
        If true, the camera is moved, so that the structure fills the image.
    size : tuple of (int, int), optional
        The width and height of the image in pixels.

    Returns
    -------
    png : bytes
        The PNG image.
    """
    data_url = _run_in_browser_thread(
        lambda: _get_page().evaluate(
            "([mvsj, fit, width, height]) => "
            "window.biotiteMolView.render(mvsj, fit, width, height)",
            [mvsj, fit, *size],
        )
    )
    return base64.b64decode(data_url.split(",", 1)[1])


def _is_camera_adjustable(view: "MolView") -> bool:
    """
    Check whether the view leaves the size of the visible region to the viewer.
    """
    from biotite.interface.molviewspec import Focus

    return all(
        snapshot.camera is None
        or (
            isinstance(snapshot.camera, Focus)
            and snapshot.camera.mask is None
            and snapshot.camera.radius_factor == 1
            and snapshot.camera.radius_extent == 0
        )
        for snapshot in view.snapshots
    )


def _roots(state: dict[str, Any]) -> list[dict[str, Any]]:
    if state.get("kind") == "multiple":
        return [snapshot["root"] for snapshot in state["snapshots"]]
    else:
        return [state["root"]]


def _ignore_light(node: dict[str, Any]) -> None:
    """
    Disable the lighting for all representations and primitives below the node.
    """
    if node["kind"] == "representation":
        node.setdefault("custom", {})["molstar_representation_params"] = {
            "ignoreLight": True
        }
    elif node["kind"] == "primitives":
        node.setdefault("custom", {})["molstar_mesh_params"] = {"ignoreLight": True}
    for child in node.get("children", []):
        _ignore_light(child)


def _run_in_browser_thread(function: Callable[[], _T]) -> _T:
    """
    Run a function that uses the browser.

    The browser is controlled from a single dedicated thread, as its synchronous
    interface does not work in a thread with a running event loop, which is the case
    for the code snippets of the tutorial.

    Parameters
    ----------
    function : callable
        The function to run.

    Returns
    -------
    result : object
        The return value of the function.
    """
    global _browser_thread
    if _browser_thread is None:
        _browser_thread = threading.Thread(target=_run_browser_tasks, daemon=True)
        _browser_thread.start()
    future: Future[_T] = Future()
    _browser_tasks.put((function, future))
    return future.result()


def _run_browser_tasks() -> None:
    while True:
        function, future = _browser_tasks.get()
        try:
            future.set_result(function())
        except BaseException as exception:
            future.set_exception(exception)


def _get_page() -> "Page":
    """
    Get a browser page that has *Mol** loaded.
    The browser is launched on the first call and reused afterwards.
    This function must run in the browser thread.
    """
    global _page
    if _page is None:
        # Only required if images are actually rendered
        from playwright.sync_api import sync_playwright

        playwright = sync_playwright().start()
        browser = playwright.chromium.launch(
            # Use software rendering to be independent of the available hardware
            args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
            + os.environ.get("BIOTITE_DOC_BROWSER_ARGS", "").split()
        )
        atexit.register(_run_in_browser_thread, playwright.stop)
        atexit.register(_run_in_browser_thread, browser.close)
        _page = browser.new_page()
        _page.add_style_tag(path=_STATIC_DIR / "molstar" / "molstar.css")
        _page.add_script_tag(path=_STATIC_DIR / "molstar" / "molstar.js")
        _page.add_script_tag(path=_STATIC_DIR / "molview.js")
    return _page
