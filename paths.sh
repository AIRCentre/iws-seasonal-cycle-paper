#!/bin/bash
# Paths shared by reproduce.sh and synthetic.sh. REPO_ROOT is this file's own folder, so the
# copy can be moved or renamed.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

DATA_DIR="$REPO_ROOT/data"
CLEAN_EXPORT="$DATA_DIR/derived/metadata_clean.csv.gz"
LIT_COVERAGE="$DATA_DIR/ISW_literature_spatial_coverage.xlsx"
MLD_DATA_DIR="$DATA_DIR/mld"            # ARMOR3D rep + nrt and the de Boyer Montegut climatology, checked against SHA256SUMS

# Python environments: the analysis, and the netCDF-4 reader the MLD sampler needs
VENV="$HOME/.venvs/isw-figures"
MLD_VENV="$HOME/.venvs/cmems"
