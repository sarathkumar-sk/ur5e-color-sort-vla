# Source this first (Git Bash): keeps every cache on D:
R="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -W)"
export UV_CACHE_DIR="$R/.cache/uv" UV_PYTHON_INSTALL_DIR="$R/.cache/python" UV_PYTHON_PREFERENCE=only-managed
export HF_HOME="$R/.cache/hf" TORCH_HOME="$R/.cache/torch" PYTHONUTF8=1
