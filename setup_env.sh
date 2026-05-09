#!/usr/bin/env bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HUGSIM_ROOT="$(cd "$SCRIPT_DIR/../HUGSIM" && pwd)"

PIXI_ENV="${HUGSIM_ROOT}/.pixi/envs/default"
if [ -d "${PIXI_ENV}/bin" ]; then
    export PATH="${PIXI_ENV}/bin:${PATH}"
else
    eval "$(cd "$HUGSIM_ROOT" && pixi shell-hook)"
fi
export PYTHONPATH="${SCRIPT_DIR}/links:${SCRIPT_DIR}:${PYTHONPATH:-}"
