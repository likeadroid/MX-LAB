# Récupère ffmpeg et libmpv pour compiler l'exe Windows, aux versions figées, et vérifie leurs
# empreintes : l'archive téléchargée, puis le fichier extrait, identique à celui testé en local.
#   ffmpeg-min/ffmpeg.exe       ffmpeg 8.1.2 essentials (gyan.dev)
#   vendor/libmpv/libmpv-2.dll  mpv v0.41.0-1434-g46787be25 (shinchiro, build du 2026-11-04)
# Prérequis : 7-Zip (7z) dans le PATH.
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')

$deps = @(
    @{
        Url     = 'https://github.com/GyanD/codexffmpeg/releases/download/8.1.2/ffmpeg-8.1.2-essentials_build.7z'
        Archive = 'E25B682664025D49034C981AFB4BAE36238A40F29A3CC1C713AD9A8B5B3528F6'
        File    = 'ffmpeg.exe'
        Target  = 'ffmpeg-min'
        Hash    = '1326DDE4C84FF1F96FE6B8916C5BED29E163E9B5DCCF995F6F3DB069D143EC5E'
    },
    @{
        Url     = 'https://github.com/shinchiro/mpv-winbuild-cmake/releases/download/20261104/mpv-dev-x86_64-20261104-git-46787be250.7z'
        Archive = '5AE0AAA85B2E690E9C574A44E10A86F3D5FE4B406EF6DFA684F5AB25E6BF6306'
        File    = 'libmpv-2.dll'
        Target  = 'vendor/libmpv'
        Hash    = '4B3FC2DBEB350820A00A1651C67F9C15958F5378E235853BC09BF4F17DF7C651'
    }
)

$work = Join-Path ([IO.Path]::GetTempPath()) "mx-lab-deps-$PID"
New-Item -ItemType Directory -Force $work | Out-Null
foreach ($dep in $deps) {
    $target = Join-Path $dep.Target $dep.File
    if ((Test-Path $target) -and (Get-FileHash $target -Algorithm SHA256).Hash -eq $dep.Hash) {
        Write-Host "$target : déjà là"
        continue
    }
    $archive = Join-Path $work ([IO.Path]::GetFileName($dep.Url))
    Write-Host "Téléchargement de $($dep.Url)"
    Invoke-WebRequest $dep.Url -OutFile $archive
    $got = (Get-FileHash $archive -Algorithm SHA256).Hash
    if ($got -ne $dep.Archive) { throw "$archive : empreinte $got, attendue $($dep.Archive)" }
    $extracted = Join-Path $work ([IO.Path]::GetFileNameWithoutExtension($archive))
    & 7z e $archive "-o$extracted" $dep.File -r -y | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "extraction de $archive impossible" }
    New-Item -ItemType Directory -Force $dep.Target | Out-Null
    Copy-Item (Join-Path $extracted $dep.File) $target -Force
    $got = (Get-FileHash $target -Algorithm SHA256).Hash
    if ($got -ne $dep.Hash) { throw "$target : empreinte $got, attendue $($dep.Hash)" }
    Write-Host "$target : vérifié"
}
Remove-Item -Recurse -Force $work
