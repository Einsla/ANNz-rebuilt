# Bring this ANNzPlus folder up to the newest released version.
# Called by Update_ANNzPlus.bat. The .venv folder (installed Python
# packages) and .git are never touched, and your workspace lives in
# Documents, outside this folder.
#
# Exit codes: 0 = updated, 3 = already up to date, 1 = failed.

$ErrorActionPreference = "Stop"
$Repository = "Einsla/ANNz-rebuilt"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path

function Get-InstalledVersion {
    $line = Select-String -Path (Join-Path $Root "pyproject.toml") `
        -Pattern '^version\s*=\s*"([^"]+)"' | Select-Object -First 1
    if ($null -eq $line) { return [version]"0.0.0" }
    return [version]$line.Matches[0].Groups[1].Value
}

try {
    # A git checkout (developers) is updated with git itself.
    $git = Get-Command git -ErrorAction SilentlyContinue
    if ((Test-Path (Join-Path $Root ".git")) -and $git) {
        Write-Host "This folder is a git checkout: updating with 'git pull'."
        $before = git -C $Root rev-parse HEAD
        git -C $Root pull --ff-only
        if ($LASTEXITCODE -ne 0) { throw "git pull failed (see above)." }
        $after = git -C $Root rev-parse HEAD
        if ($before -eq $after) {
            Write-Host "Already up to date (version $(Get-InstalledVersion))."
            exit 3
        }
        Write-Host "Updated to version $(Get-InstalledVersion)."
        exit 0
    }

    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    $installed = Get-InstalledVersion
    Write-Host "Installed version: $installed. Looking for the newest release..."
    $tags = Invoke-RestMethod -UseBasicParsing `
        -Headers @{ "User-Agent" = "ANNzPlus-updater" } `
        -Uri "https://api.github.com/repos/$Repository/tags?per_page=100"
    $latest = $tags | Where-Object { $_.name -match '^v\d+\.\d+\.\d+$' } |
        ForEach-Object { [version]($_.name.Substring(1)) } |
        Sort-Object -Descending | Select-Object -First 1
    if ($null -eq $latest) { throw "No released versions were found on GitHub." }
    if ($latest -le $installed) {
        Write-Host "Already up to date (newest release: $latest)."
        exit 3
    }

    Write-Host "Downloading version $latest..."
    $temp = Join-Path ([IO.Path]::GetTempPath()) ("ANNzPlus-update-" + [guid]::NewGuid())
    New-Item -ItemType Directory -Path $temp | Out-Null
    $zip = Join-Path $temp "annzplus.zip"
    Invoke-WebRequest -UseBasicParsing -OutFile $zip `
        -Uri "https://github.com/$Repository/archive/refs/tags/v$latest.zip"
    Expand-Archive -Path $zip -DestinationPath $temp
    $source = Get-ChildItem -Path $temp -Directory | Select-Object -First 1
    if ($null -eq $source) { throw "The downloaded ZIP was empty." }

    Write-Host "Copying the new files into $Root (keeping .venv)..."
    robocopy $source.FullName $Root /E /XD .venv .git /NFL /NDL /NJH /NJS /NP | Out-Null
    # robocopy: 0-7 mean success (files copied or already the same).
    if ($LASTEXITCODE -ge 8) { throw "Copying the new files failed (robocopy $LASTEXITCODE)." }
    Remove-Item -Recurse -Force $temp -ErrorAction SilentlyContinue
    Write-Host "Updated to version $latest."
    exit 0
}
catch {
    Write-Host ""
    Write-Host "The update failed: $($_.Exception.Message)"
    exit 1
}
