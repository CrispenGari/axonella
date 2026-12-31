Contributing
============

Work from a branch of the `Axonella repository
<https://github.com/CrispenGari/axonella>`_. Keep the public constructors
and existing checkpoint keys compatible when changing model code.

Test a change
-------------

.. code-block:: console

   $ python -m pip install -e ".[dev]"
   $ python -m ruff check axonella tests
   $ python -m pytest -m "not online"
   $ python -m build
   $ python -m twine check --strict dist/*

Use the manual **Axonella tests** GitHub Actions run to check the public
weights from a clean cache. For a new checkpoint, test both offline loading
and a real download, compare the output with the training implementation,
and record the source, class order, preprocessing, version and digest.

Build this site
---------------

Use Python 3.12 in a separate virtual environment. Run these commands at the
repository root.

.. code-block:: console

   $ python -m pip install -r docs/requirements.txt
   $ python -m sphinx -W --keep-going -b html docs/source docs/build/html
   $ python -m http.server 8000 --bind 127.0.0.1 --directory docs/build/html

Open ``http://127.0.0.1:8000/`` and check the updated pages and their
navigation. Commit source files and figures. Generated HTML belongs in the
ignored build directory.

Before opening a pull request
-----------------------------

Describe the change, include tests and update the relevant usage guide.
Avoid adding raw medical images, environment files and API credentials.
Maintainers can follow the `release guide
<https://github.com/CrispenGari/axonella/blob/main/docs/publishing.md>`_ for
the package and documentation release procedure.
