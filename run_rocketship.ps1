$ErrorActionPreference = "Stop"

function Resolve-Python {
    if (Test-Path ".\.venv\Scripts\python.exe") {
        return ".\.venv\Scripts\python.exe"
    }

    if (Test-PythonCommand "python") {
        return "python"
    }

    if (Test-PythonCommand "py") {
        return "py"
    }

    throw "Python was not found. Install Python 3.11 or newer, then run this script again."
}

function Test-PythonCommand($CommandName) {
    try {
        & $CommandName --version *> $null
        return $LASTEXITCODE -eq 0
    }
    catch {
        return $false
    }
}

$pythonCommand = Resolve-Python
$version = & $pythonCommand -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
if ([version]$version -ge [version]"3.13") {
    throw "Rocketship needs Python 3.11 or 3.12. Your active Python is $version. Install Python 3.12, then run this script again."
}

if (-not (Test-Path ".\.venv\Scripts\python.exe")) {
    & $pythonCommand -m venv .venv
    $pythonCommand = ".\.venv\Scripts\python.exe"
}

& $pythonCommand -m pip install -r requirements.txt
& $pythonCommand -m streamlit run app.py
