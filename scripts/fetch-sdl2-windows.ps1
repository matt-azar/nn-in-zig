# Downloads the official prebuilt SDL2 and SDL2_ttf development libraries for
# Windows into the `deps` folder at the project root. `zig build` uses them
# from there when they are present.
#
# `zig build` normally downloads these libraries itself, so this script is only
# needed when that download fails (for example with `TlsInitializationFailed`).
#
# Usage, from the project root:
#   powershell -ExecutionPolicy Bypass -File scripts\fetch-sdl2-windows.ps1

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$packages = @(
    @{
        Name   = "SDL2"
        Url    = "https://github.com/libsdl-org/SDL/releases/download/release-2.32.10/SDL2-devel-2.32.10-VC.zip"
        Sha256 = "af347939395a58b365846aaea27391e69f9ec9d4dd650d6ac40802159b418a6e"
    },
    @{
        Name   = "SDL2_ttf"
        Url    = "https://github.com/libsdl-org/SDL_ttf/releases/download/release-2.24.0/SDL2_ttf-devel-2.24.0-VC.zip"
        Sha256 = "2dea8ea01e04756ead27e196a681034ed71342562a75b512ea279fcdfde83307"
    }
)

$deps = Join-Path (Split-Path -Parent $PSScriptRoot) "deps"
New-Item -ItemType Directory -Force -Path $deps | Out-Null

foreach ($package in $packages) {
    $name = $package.Name
    $zip = Join-Path $deps "$name.zip"
    $staging = Join-Path $deps "$name-staging"
    $destination = Join-Path $deps $name

    Write-Host "Downloading $name..."
    Invoke-WebRequest -Uri $package.Url -OutFile $zip -UseBasicParsing

    $hash = (Get-FileHash -Path $zip -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($hash -ne $package.Sha256) {
        Remove-Item -Force $zip
        throw "Checksum mismatch for $name (expected $($package.Sha256), got $hash)."
    }

    if (Test-Path $staging) { Remove-Item -Recurse -Force $staging }
    Expand-Archive -Path $zip -DestinationPath $staging

    # The archive contains a single versioned top-level folder.
    $inner = Get-ChildItem -Directory -Path $staging | Select-Object -First 1
    if (Test-Path $destination) { Remove-Item -Recurse -Force $destination }
    Move-Item -Path $inner.FullName -Destination $destination

    Remove-Item -Recurse -Force $staging
    Remove-Item -Force $zip
}

Write-Host "Done. SDL2 is in $deps; now run: zig build run"
