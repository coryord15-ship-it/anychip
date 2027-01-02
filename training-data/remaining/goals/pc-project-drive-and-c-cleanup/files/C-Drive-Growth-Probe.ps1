# C-Drive-Growth-Probe.ps1
# Read-only inventory: where did the space on C: go since the Oct 27 migration to D:?
# Baseline: C: had 271.2 GB free on Oct 27, 2026 after the migration.
# On Nov 7, 2026 C: showed 132 GB free (146 GB after emptying the Recycle Bin).
# This script DELETES NOTHING and CHANGES NOTHING. It only measures and writes
# one results text file next to itself.
#
# Coverage (scoped on purpose - no whole-drive blind walk):
#   1. Free space and the big loose files at the root of C:
#   2. Size of every immediate subfolder of C:\
#   3. Size of every immediate subfolder of the user profile,
#      AppData\Local, AppData\Roaming, and C:\ProgramData
#   4. Known model/cache suspects, measured individually
#   5. Files over 500 MB modified since Oct 27, 2026 inside the user
#      profile and C:\ProgramData (the growth window)
# Junctions and symlinks are excluded from every measurement: folder sizes
# use robocopy /XJ, child listings filter out reparse points, and the
# big-file sweep walks folder by folder and never steps into a junction --
# so the C:\sp-ai junction to D: is NOT counted as C: usage.
# Slow steps are announced BEFORE they run.

$ErrorActionPreference = "Continue"
$ResultsPath = Join-Path $PSScriptRoot "C-DRIVE-PROBE-RESULTS.txt"
$Lines = New-Object System.Collections.Generic.List[string]

function Note {
    param([string]$Text)
    Write-Host $Text
    $Lines.Add($Text)
}

function Measure-Folder {
    param([string]$Path)
    # robocopy list-only mode: counts bytes without copying anything.
    # /XJ excludes junctions, /R:0 /W:0 means never wait on a locked file.
    # Returns -1 when robocopy reports no byte total (folder could not be
    # read at all), so the results can say "could not read" instead of a
    # fake 0 that looks like an empty folder.
    $out = robocopy $Path "C:\__probe_null_dest__" /L /E /BYTES /XJ /R:0 /W:0 /NFL /NDL /NJH 2>$null
    foreach ($line in $out) {
        if ($line -match "Bytes\s*:\s*(\d+)") {
            return [int64]$Matches[1]
        }
    }
    return [int64](-1)
}

function Size-GB {
    param([int64]$Bytes)
    return [math]::Round($Bytes / 1GB, 2)
}

function Format-Size {
    param([int64]$Bytes)
    if ($Bytes -lt 0) { return "n/a (could not read)" }
    return ("{0} GB" -f (Size-GB $Bytes))
}

function Measure-Children {
    param([string]$Parent, [string]$Label)
    Note ""
    Note ("=== " + $Label + " : " + $Parent + " ===")
    if (-not (Test-Path $Parent)) {
        Note "  (not present, skipped)"
        return
    }
    Note "  This step walks each subfolder once and can take a few minutes. Please wait."
    $rows = @()
    $children = Get-ChildItem $Parent -Directory -Force -ErrorAction SilentlyContinue |
        Where-Object { -not ($_.Attributes -band [IO.FileAttributes]::ReparsePoint) }
    foreach ($child in $children) {
        Write-Host ("  measuring " + $child.Name + " ...")
        $size = Measure-Folder $child.FullName
        $rows += [pscustomobject]@{ Name = $child.Name; Bytes = $size }
    }
    foreach ($row in ($rows | Sort-Object Bytes -Descending)) {
        Note ("  {0,10}  {1}" -f (Format-Size $row.Bytes), $row.Name)
    }
}

function Find-BigFiles {
    param([string]$Root, [datetime]$Cutoff)
    # Manual folder-by-folder walk. Get-ChildItem -Recurse on Windows
    # PowerShell 5.1 can follow directory junctions (legacy AppData
    # junctions loop, and a junction to another drive would report that
    # drive's files as C: files), so this walk checks every folder's
    # attributes itself and never steps into a reparse point.
    $found = @()
    if (-not (Test-Path $Root)) { return $found }
    $stack = New-Object System.Collections.Generic.Stack[string]
    $stack.Push($Root)
    while ($stack.Count -gt 0) {
        $dir = $stack.Pop()
        $items = Get-ChildItem $dir -Force -ErrorAction SilentlyContinue
        foreach ($item in $items) {
            if ($item.PSIsContainer) {
                if (-not ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
                    $stack.Push($item.FullName)
                }
            } elseif ($item.Length -gt 500MB -and $item.LastWriteTime -ge $Cutoff) {
                $found += $item
            }
        }
    }
    return $found
}

$started = Get-Date
Note "C: DRIVE GROWTH PROBE - read-only, nothing is deleted or moved"
Note ("Started: " + $started.ToString("yyyy-MM-dd HH:mm:ss"))
Note "Baseline: 271.2 GB free on Oct 27, 2026; 132 GB free on Nov 7, 2026 (146 GB after Recycle Bin)."
Note "Junctions (folders that point at another drive, like sp-ai to D:) are"
Note "excluded from every size below, so nothing on D: is counted as C: usage."

$drive = Get-PSDrive C
Note ""
Note ("C: free now: {0} GB of {1} GB used" -f (Size-GB $drive.Free), (Size-GB ($drive.Used + $drive.Free)))

Note ""
Note "=== Big loose files at the root of C:\ ==="
Get-ChildItem "C:\" -File -Force -ErrorAction SilentlyContinue |
    Sort-Object Length -Descending |
    ForEach-Object { Note ("  {0,10} GB  {1}" -f (Size-GB $_.Length), $_.Name) }

Measure-Children "C:\" "Top level of C:"
$userProfile = $env:USERPROFILE
Measure-Children $userProfile "User profile"
Measure-Children (Join-Path $userProfile "AppData\Local") "AppData Local"
Measure-Children (Join-Path $userProfile "AppData\Roaming") "AppData Roaming"
Measure-Children "C:\ProgramData" "ProgramData"

Note ""
Note "=== Named suspects, measured individually ==="
Note "  This step can also take a few minutes. Please wait."
$suspects = @(
    (Join-Path $userProfile ".lmstudio"),
    (Join-Path $userProfile ".ollama"),
    (Join-Path $userProfile ".cache"),
    (Join-Path $userProfile "AppData\Local\Temp"),
    (Join-Path $userProfile "AppData\Local\CrashDumps"),
    (Join-Path $userProfile "AppData\Local\UnrealEngine"),
    (Join-Path $userProfile "Downloads")
)
foreach ($path in $suspects) {
    if (Test-Path $path) {
        Write-Host ("  measuring " + $path + " ...")
        Note ("  {0,10}  {1}" -f (Format-Size (Measure-Folder $path)), $path)
    } else {
        Note ("  (absent)   {0}" -f $path)
    }
}

Note ""
Note "=== Files over 500 MB modified since Oct 27, 2026 (growth window) ==="
Note "  Scoped to the user profile and C:\ProgramData only, junctions skipped."
Note "  This is the slowest step and can take several minutes. Please wait."
$cutoff = Get-Date "2026-10-27T00:00:00"
$big = @()
foreach ($root in @($userProfile, "C:\ProgramData")) {
    $big += Find-BigFiles $root $cutoff
}
if ($big.Count -eq 0) {
    Note "  None found in the scoped roots."
} else {
    $big | Sort-Object Length -Descending | ForEach-Object {
        Note ("  {0,10} GB  {1}  {2}" -f (Size-GB $_.Length), $_.LastWriteTime.ToString("yyyy-MM-dd"), $_.FullName)
    }
}

$driveEnd = Get-PSDrive C
Note ""
Note ("C: free at end: {0} GB" -f (Size-GB $driveEnd.Free))
Note ("Finished: " + (Get-Date).ToString("yyyy-MM-dd HH:mm:ss"))
$Lines | Set-Content -Path $ResultsPath -Encoding ASCII
Write-Host ""
Write-Host ("Results written to: " + $ResultsPath)
