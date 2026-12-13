# Build standalone Windows distribution (PyInstaller --onedir, external configs/profiles/models)
param(
    [switch]$IncludeHandModel,
    [switch]$ExcludeHandModel,
    [switch]$IncludeUsVosk,
    [switch]$IncludeDictation,
    [switch]$SkipBuild
)

$ErrorActionPreference = "Stop"

$Py = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
    throw "Virtual environment .venv not found. Create it with Python 3.12 first."
}

$hasPyInstaller = $false
try {
    & $Py -c "import PyInstaller" 2>$null
    if ($LASTEXITCODE -eq 0) { $hasPyInstaller = $true }
} catch {
    $hasPyInstaller = $false
}
if (-not $hasPyInstaller) {
    Write-Host "Installing PyInstaller via uv..."
    uv pip install --python $Py pyinstaller
}

Write-Host "Ensuring required offline models are downloaded..."
$dlArgs = @("scripts\download_models.py", "--with-en-in")
if (-not $ExcludeHandModel -or $IncludeHandModel) { $dlArgs += "--with-hand" }
if (-not $IncludeUsVosk) { $dlArgs += "--skip-vosk-us" }
& $Py @dlArgs

$AppName = "HandsFreeControl"
$DistRoot = if ($IncludeDictation) { "dist\HandsFreeControl-v1.0-full-win64" } else { "dist\HandsFreeControl-v1.0-win64" }

if (-not $SkipBuild) {
    Write-Host "Building standalone executable via PyInstaller (--onedir)..."
    $pyiArgs = @(
        "-m", "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--name", $AppName,
        "--exclude-module", "torch",
        "--exclude-module", "pytest",
        "--exclude-module", "IPython",
        "--exclude-module", "matplotlib.tests",
        "--exclude-module", "tkinter.test",
        "--exclude-module", "sherpa_onnx",
        "--exclude-module", "sherpa_onnx_core",
        "--collect-all", "mediapipe",
        "--collect-all", "vosk",
        "--collect-all", "onnxruntime",
        "--collect-all", "comtypes"
    )
    if (-not $IncludeDictation) {
        $pyiArgs += @(
            "--exclude-module", "faster_whisper",
            "--exclude-module", "ctranslate2",
            "--exclude-module", "av",
            "--exclude-module", "huggingface_hub",
            "--exclude-module", "tokenizers",
            "--exclude-module", "hf_xet"
        )
    }
    $pyiArgs += "src\handsfree\main.py"
    & $Py @pyiArgs
}

if (Test-Path $DistRoot) { Remove-Item $DistRoot -Recurse -Force }
Copy-Item "dist\$AppName" $DistRoot -Recurse -Force

# Place user-editable configs, profiles, models, and license docs OUTSIDE _internal\ (FR-6.2)
Copy-Item "config.yaml" "$DistRoot\config.yaml" -Force
New-Item -ItemType Directory -Force -Path "$DistRoot\configs" | Out-Null
Copy-Item "configs\default.yaml" "$DistRoot\configs\default.yaml" -Force
Copy-Item "profiles" "$DistRoot\profiles" -Recurse -Force

New-Item -ItemType Directory -Force -Path "$DistRoot\models" | Out-Null
Copy-Item "models\face_landmarker.task" "$DistRoot\models\face_landmarker.task" -Force
Copy-Item "models\silero_vad.onnx" "$DistRoot\models\silero_vad.onnx" -Force
if (Test-Path "models\vosk-model-small-en-in-0.4") {
    Copy-Item "models\vosk-model-small-en-in-0.4" "$DistRoot\models\vosk-model-small-en-in-0.4" -Recurse -Force
}
if ($IncludeUsVosk -and (Test-Path "models\vosk-model-small-en-us-0.15")) {
    Copy-Item "models\vosk-model-small-en-us-0.15" "$DistRoot\models\vosk-model-small-en-us-0.15" -Recurse -Force
}
if ((-not $ExcludeHandModel -or $IncludeHandModel) -and (Test-Path "models\hand_landmarker.task")) {
    Copy-Item "models\hand_landmarker.task" "$DistRoot\models\hand_landmarker.task" -Force
}

Copy-Item "README.md" "$DistRoot\README.md" -Force
Copy-Item "LICENSE" "$DistRoot\LICENSE" -Force
Copy-Item "THIRD_PARTY_LICENSES.md" "$DistRoot\THIRD_PARTY_LICENSES.md" -Force

$ZipOut = "$DistRoot.zip"
if (Test-Path $ZipOut) { Remove-Item $ZipOut -Force }
& $Py -c "import pathlib, zipfile; src = pathlib.Path(r'$DistRoot'); out = pathlib.Path(r'$ZipOut'); zf = zipfile.ZipFile(out, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6); [zf.write(p, p.relative_to(src.parent)) for p in src.rglob('*') if p.is_file()]; zf.close(); print(f'Built release archive: {out} ({out.stat().st_size / 1048576:.1f} MB)')"

$Hash = (Get-FileHash -Algorithm SHA256 -Path $ZipOut).Hash.ToLowerInvariant()
$HashFile = "$ZipOut.sha256"
"$Hash  $(Split-Path -Leaf $ZipOut)" | Set-Content -Path $HashFile -Encoding ASCII
Write-Host "SHA-256 ($HashFile): $Hash"
