"""
Display of :class:`biotite.interface.molviewspec.MolView` objects as interactive
*Mol** canvas in the documentation.
"""

__author__ = "Patrick Kunzmann"
__all__ = [
    "MOLSTAR_VERSION",
    "download_molstar",
    "illustrative",
    "embed_molview",
    "render_png",
]

import atexit
import base64
import hashlib
import json
import os
from pathlib import Path
import requests

MOLSTAR_VERSION = "5.13.1"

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

_page = None


def download_molstar(directory):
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
            _MOLSTAR_URL.format(version=MOLSTAR_VERSION, path=path), timeout=60
        )
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != digest:
            raise ValueError(f"'{file_name}' of Mol* has an unexpected checksum")
        file_path.write_bytes(response.content)


def illustrative(state):
    """
    Apply the *illustrative* style of *Mol** to a *MolViewSpec* state.

    This uses *Mol** specific extensions of the *MolViewSpec* format.

    Parameters
    ----------
    state : dict
        The *MolViewSpec* state.
        It is modified in-place.

    Returns
    -------
    state : dict
        The input `state`.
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
    return state


def embed_molview(view):
    """
    Write the given view in the illustrative style into a file, from which the
    *Mol** canvas in the documentation is created.

    Parameters
    ----------
    view : MolView
        The view to be displayed.

    Returns
    -------
    html : str
        The HTML element that shows the view.
    mvsj : str
        The *MolViewSpec* state as JSON string.

    Notes
    -----
    If the view does not define the size of the visible region, the canvas moves the
    camera, so that the structure fills the canvas.
    """
    state = illustrative(view.serialize(compress=True))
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
    fit = "true" if _is_camera_adjustable(view) else "false"
    return f'<div class="molview" data-mvs="{name}" data-fit="{fit}"></div>', mvsj


def render_png(mvsj, fit=True, size=_IMAGE_SIZE):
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
    data_url = _get_page().evaluate(
        "([mvsj, fit, width, height]) => "
        "window.biotiteMolView.render(mvsj, fit, width, height)",
        [mvsj, fit, *size],
    )
    return base64.b64decode(data_url.split(",", 1)[1])


def _is_camera_adjustable(view):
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


def _roots(state):
    if state.get("kind") == "multiple":
        return [snapshot["root"] for snapshot in state["snapshots"]]
    else:
        return [state["root"]]


def _ignore_light(node):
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


def _get_page():
    """
    Get a browser page that has *Mol** loaded.
    The browser is launched on the first call and reused afterwards.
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
        atexit.register(playwright.stop)
        atexit.register(browser.close)
        _page = browser.new_page()
        _page.add_style_tag(path=_STATIC_DIR / "molstar" / "molstar.css")
        _page.add_script_tag(path=_STATIC_DIR / "molstar" / "molstar.js")
        _page.add_script_tag(path=_STATIC_DIR / "molview.js")
    return _page
