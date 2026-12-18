"""MkDocs hook: hide griffe's "No type or annotation" notes.

qcml documents argument types in the docstrings (Google style), so griffe's
warnings that the signatures lack annotations are not useful. Real problems
(broken links, missing files) are still reported, so ``mkdocs build --strict``
works.
"""

import logging


class _DropMissingTypes(logging.Filter):
    def filter(self, record):
        return "No type or annotation" not in record.getMessage()


def on_startup(command, dirty):
    for name in ("griffe", "mkdocs.plugins.griffe", "mkdocs.plugins.mkdocstrings"):
        logging.getLogger(name).addFilter(_DropMissingTypes())
