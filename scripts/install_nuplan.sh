#!/usr/bin/env bash
set -euo pipefail

conda create -y -n nuplan python=3.9
conda activate nuplan

# install nuplan-devkit into vendor/ (ignored by git by default)
mkdir -p vendor
cd vendor
if [ ! -d "nuplan-devkit" ]; then
  git clone https://github.com/motional/nuplan-devkit.git
fi
cd nuplan-devkit
pip install -e .
pip install -r requirements.txt

echo "nuplan-devkit installed in vendor/nuplan-devkit"
echo "If you prefer submodules: git submodule add https://github.com/motional/nuplan-devkit vendor/nuplan-devkit"
