$ErrorActionPreference = "Stop"

$repositoryRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$launcher = Join-Path $repositoryRoot "Run_ANNzPlus.bat"

if (-not (Test-Path -LiteralPath $launcher)) {
    throw "Run_ANNzPlus.bat was not found in $repositoryRoot"
}

$desktop = [Environment]::GetFolderPath("Desktop")
$startMenu = [Environment]::GetFolderPath("Programs")
$menuFolder = Join-Path $startMenu "ANNzPlus Python"
New-Item -ItemType Directory -Path $menuFolder -Force | Out-Null

$wsh = New-Object -ComObject WScript.Shell

function New-ANNzShortcut([string]$shortcutPath) {
    $shortcut = $wsh.CreateShortcut($shortcutPath)
    $shortcut.TargetPath = Join-Path $env:SystemRoot "System32\cmd.exe"
    $shortcut.Arguments = '/c "' + $launcher + '"'
    $shortcut.WorkingDirectory = $repositoryRoot
    $shortcut.Description = "Launch the ANNzPlus Python galaxy redshift analysis app"
    $pythonIcon = Join-Path $repositoryRoot ".venv\Scripts\python.exe"
    if (Test-Path -LiteralPath $pythonIcon) {
        $shortcut.IconLocation = "$pythonIcon,0"
    }
    $shortcut.Save()
}

New-ANNzShortcut (Join-Path $desktop "ANNzPlus Python.lnk")
New-ANNzShortcut (Join-Path $menuFolder "ANNzPlus Python.lnk")

# Start Menu entry for the updater.
$updater = Join-Path $repositoryRoot "Update_ANNzPlus.bat"
if (Test-Path -LiteralPath $updater) {
    $shortcut = $wsh.CreateShortcut((Join-Path $menuFolder "Update ANNzPlus Python.lnk"))
    $shortcut.TargetPath = Join-Path $env:SystemRoot "System32\cmd.exe"
    $shortcut.Arguments = '/c "' + $updater + '"'
    $shortcut.WorkingDirectory = $repositoryRoot
    $shortcut.Description = "Update ANNzPlus Python to the newest release"
    $shortcut.Save()
}

Write-Host "Created desktop and Start Menu shortcuts."
