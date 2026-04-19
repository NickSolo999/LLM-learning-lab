#!/bin/bash
set -e

PROJ_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJ_DIR"

echo "=== LLM Learning Lab Conda Setup ==="
echo ""
echo "Preferred path: create the shared notebook environment with Conda"
echo ""
echo "  cd $PROJ_DIR"
echo "  conda env create -f environment.yml"
echo "  conda activate llm-learning-lab"
echo "  python -m ipykernel install --user --name llm-learning-lab --display-name 'LLM Learning Lab'"
echo "  jupyter lab"
echo ""
echo "If the environment already exists:"
echo "  conda env update -f environment.yml --prune"
echo ""
echo "A pip fallback requirements.txt is still present, but Conda is now the main entry point."
