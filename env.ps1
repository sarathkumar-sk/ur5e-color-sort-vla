# Run this first in every new PowerShell window:  . .\env.ps1
$R = $PSScriptRoot
$env:UV_CACHE_DIR = "$R\.cache\uv"; $env:UV_PYTHON_INSTALL_DIR = "$R\.cache\python"
$env:UV_PYTHON_PREFERENCE = "only-managed"
$env:HF_HOME = "$R\.cache\hf"; $env:TORCH_HOME = "$R\.cache\torch"
$env:PYTHONUTF8 = "1"
$env:PATH = "$R\.venv\Scripts;$env:PATH"
