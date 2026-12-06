#!/bin/sh
# Start the annotation interface from a clone of the repository (coordinator's copy).
# Set ABISS_ANNOTATION_PYTHON to a Python with the requirements, and ABISS_MACHINE_FILE to the
# machine file whose [databases] table gives the database roots.
set -eu
annotation_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$annotation_dir/.."
annotation_python=${ABISS_ANNOTATION_PYTHON:-python3}
if ! "$annotation_python" -c 'import streamlit, pandas' >/dev/null 2>&1; then
    echo 'Install the dependencies first: python3 -m pip install -r annotation_tool/requirements.txt'
    exit 1
fi
exec "$annotation_python" -m streamlit run "$annotation_dir/app.py" --server.address 127.0.0.1 --server.port 8517 --browser.gatherUsageStats false "$@"
