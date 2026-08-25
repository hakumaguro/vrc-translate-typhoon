# Package vrc-translate-typhoon into a standalone Windows bundle that needs
# neither Rust nor Python on the target machine.
#
#   powershell -ExecutionPolicy Bypass -File package.ps1
#
# Produces:
#   dist-bundle\vrc-translate-typhoon\        (the runnable folder)
#   dist-bundle\vrc-translate-typhoon.zip     (zip of the same)
#
# Steps: build the Rust app (release, default pure-Rust ASR - no
# python-asr-fallback), then assemble it plus the ONNX model files and config
# into one folder. No Python, no PyInstaller: ASR runs in-process (src/asr.rs)
# and ONNX Runtime is statically linked into the exe (verified empirically
# during ticket #8 - running the built exe from a directory with no
# onnxruntime.dll/DirectML.dll present works fine; nothing needs bundling
# beyond the exe itself and the model data files below).

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$out  = Join-Path $root "dist-bundle\vrc-translate-typhoon"
$modelDir = Join-Path $root "service\typhoon_export"
$modelFiles = @(
    "encoder-typhoon-asr-realtime.onnx",
    "decoder_joint-typhoon-asr-realtime.onnx",
    "vocab.txt"
)

Write-Host "==> Checking ASR model files..." -ForegroundColor Cyan
$missing = $modelFiles | Where-Object { -not (Test-Path (Join-Path $modelDir $_)) }
if ($missing.Count -gt 0) {
    throw "Missing from ${modelDir}: $($missing -join ', ')`n" +
          "Generate the model files first:`n" +
          "  cd service; .venv\Scripts\python.exe export_onnx.py`n" +
          "(see CLAUDE.md's 'Generating the ASR model files' section if service\.venv isn't set up yet)"
}

Write-Host "==> Building Rust app (release)..." -ForegroundColor Cyan
cargo build --release
if ($LASTEXITCODE -ne 0) { throw "cargo build failed" }

Write-Host "==> Assembling bundle at $out ..." -ForegroundColor Cyan
if (Test-Path $out) { Remove-Item $out -Recurse -Force }
New-Item -ItemType Directory -Path $out -Force | Out-Null
New-Item -ItemType Directory -Path "$out\service\typhoon_export" -Force | Out-Null

Copy-Item "$root\target\release\vrc-translate-typhoon.exe" $out
# Ship the key-less template as config.toml — the recipient fills in their own
# personal DeepL/Anthropic keys. NEVER bundle the real config.toml.
Copy-Item "$root\config.example.toml" "$out\config.toml"
Copy-Item "$root\README.md" $out -ErrorAction SilentlyContinue
# NOTICE.md carries the CC-BY-4.0 attribution the bundled model requires -
# unlike README, its absence has license-compliance consequences, so let a
# failed copy stop the build loudly rather than silently ship without it.
Copy-Item "$root\NOTICE.md" $out
foreach ($f in $modelFiles) {
    Copy-Item (Join-Path $modelDir $f) "$out\service\typhoon_export"
}

$zip = Join-Path $root "dist-bundle\vrc-translate-typhoon.zip"
if (Test-Path $zip) { Remove-Item $zip -Force }
Write-Host "==> Zipping to $zip ..." -ForegroundColor Cyan
Compress-Archive -Path $out -DestinationPath $zip

$size = "{0:N1} MB" -f ((Get-ChildItem $out -Recurse -File | Measure-Object Length -Sum).Sum / 1MB)
Write-Host "==> Done. Bundle is $size at:`n    $out`n    $zip" -ForegroundColor Green
