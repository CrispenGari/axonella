SPHINXBUILD ?= python -m sphinx
SPHINXOPTS ?= -W --keep-going
SOURCEDIR = source
BUILDDIR = build

.PHONY: help html clean

help:
	$(SPHINXBUILD) -M help "$(SOURCEDIR)" "$(BUILDDIR)"

html:
	$(SPHINXBUILD) -b html $(SPHINXOPTS) "$(SOURCEDIR)" "$(BUILDDIR)/html"

clean:
	$(SPHINXBUILD) -M clean "$(SOURCEDIR)" "$(BUILDDIR)"
