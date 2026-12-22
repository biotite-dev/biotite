import re
import shutil
from os.path import dirname, join, splitext
import molview
from sphinx_gallery.py_source_parser import extract_file_config
from sphinx_gallery.scrapers import figure_rst
from biotite.interface.molviewspec import MolView

STATIC_IMAGE_COMMAND = "static_image"

# The views that were already shown for each example script
_shown_views = {}
_IMAGE_SIZE_PATTERN = re.compile(
    r"^#\s*molview_image_size\s*=\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)", re.MULTILINE
)


def static_image_scraper(block, block_vars, gallery_conf):
    script_dir = dirname(block_vars["src_file"])
    image_sources = []
    _, code, _ = block
    # Search for `sphinx_gallery_static_image` commands
    block_conf = extract_file_config(code)
    if STATIC_IMAGE_COMMAND not in block_conf:
        return ""

    image_sources = [
        join(script_dir, image_name.strip())
        for image_name in block_conf[STATIC_IMAGE_COMMAND].split(",")
    ]

    # Copy the images into the 'gallery' directory under a canonical
    # sphinx-gallery name
    image_destinations = []
    image_path_iterator = block_vars["image_path_iterator"]
    for image in image_sources:
        suffix = splitext(image)[1]
        image_destination = image_path_iterator.next()
        # Replace destination file suffix with the suffix from the input
        # file, e.g. '.png' with '.gif' for animated images
        image_destination = splitext(image_destination)[0] + suffix
        image_destinations.append(image_destination)
        shutil.copy(image, image_destination)

    # Generate rST for detected image files
    return figure_rst(image_destinations, gallery_conf["src_dir"])


def molview_scraper(block, block_vars, gallery_conf):
    """
    Show each new or changed :class:`MolView` object in an example script as
    interactive canvas and provide its image, to make it available as thumbnail.
    """
    shown_views = _shown_views.setdefault(block_vars["src_file"], set())
    # The image size can be customized via a comment in the code block
    size_match = _IMAGE_SIZE_PATTERN.search(block[1])
    image_options = {}
    if size_match is not None:
        image_options["size"] = (int(size_match.group(1)), int(size_match.group(2)))
    rst = ""
    for obj in block_vars["example_globals"].values():
        if not isinstance(obj, MolView):
            continue
        html, mvsj, image_path = molview.embed_molview(obj)
        if html in shown_views:
            continue
        shown_views.add(html)
        thumbnail_path = next(block_vars["image_path_iterator"])
        if image_options:
            fit = 'data-fit="true"' in html
            with open(thumbnail_path, "wb") as image_file:
                image_file.write(molview.render_png(mvsj, fit, **image_options))
        else:
            shutil.copy(image_path, thumbnail_path)
        rst += f"\n\n.. raw:: html\n\n    {html}\n\n"
    return rst
