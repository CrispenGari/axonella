"""Sphinx configuration. The docs build never imports torch or downloads weights."""

import ast
import os
from pathlib import Path

project = "Axonella"
author = "Tinashe Crispen Garidzira"
copyright = f"2026, {author}"
root = Path(__file__).resolve().parents[2]
init = root / "axonella" / "__init__.py"
release = "0.1.0"  # Allows the standalone documentation bundle to build.
if init.exists():
    for node in ast.parse(init.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "__version__"
            for target in node.targets
        ):
            release = ast.literal_eval(node.value)
            break
    else:
        raise ValueError("Declare __version__ in axonella/__init__.py.")
version = release

extensions = ["sphinx.ext.mathjax"]
language = "en"
root_doc = "index"
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
highlight_language = "python"
pygments_style = "friendly"
nitpicky = True
html_theme = "sphinx_rtd_theme"
html_title = f"Axonella {release}"
html_short_title = "Axonella"
html_static_path = ["_static"]
html_css_files = ["css/custom.css"]
html_show_sourcelink = False
html_baseurl = os.getenv("READTHEDOCS_CANONICAL_URL", "")
html_theme_options = {
    "style_nav_header_background": "#145943",
    "navigation_depth": 2,
    "collapse_navigation": True,
    "sticky_navigation": True,
}
html_context = {"READTHEDOCS": os.environ.get("READTHEDOCS") == "True"}
