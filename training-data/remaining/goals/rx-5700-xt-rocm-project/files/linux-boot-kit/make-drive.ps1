# Joe Link Linux boot kit - STEP 1 (run on Windows, in this kit folder).
# Downloads Ubuntu 24.04.5.1 LTS itself, verifies it against Canonical's
# published SHA-256, and builds the boot USB with the autoinstall seed
# files included. Nothing else to fetch, nothing separate.
#
#   powershell -ExecutionPolicy Bypass -File .\make-drive.ps1
#
# The USB stick you pick gets ERASED. The script makes you type the disk
# number and the word ERASE before it touches anything.

$ErrorActionPreference = "Stop"
$IsoName = "ubuntu-24.04.5.1-desktop-amd64.iso"
$IsoUrl  = "https://releases.ubuntu.com/24.04/$IsoName"
$IsoHash = "4da4a0c9035da8e68a59a838674f403f0a54472c78a83b4fb7f78d03588f85a7"
$IsoMirror = "https://mirrors.kernel.org/ubuntu-releases/24.04/$IsoName"
$KitDir  = Split-Path -Parent $MyInvocation.MyCommand.Path
$IsoPath = Join-Path $KitDir $IsoName

Write-Host "=== Joe Link Linux kit: Ubuntu download ===" -ForegroundColor Cyan

function Get-Iso {
    Write-Host "Downloading $IsoName from releases.ubuntu.com (about 6 GB)..."
    # curl.exe ships with Windows 11. (BITS got a 403 from Canonical's
    # CDN on the first live run, Dec 9 2026. The real cause, found
    # the same night: the 24.04.3 ISO itself returns 403 on
    # releases.ubuntu.com now that 24.04.5.1 is the current point
    # release - superseded point-release files get blocked there.
    # curl writes its progress meter to stderr, which PowerShell's
    # "Stop" preference turns into a fake error - so the preference is
    # relaxed for this one call and stderr is shown as plain text.)
    $curl = "$env:SystemRoot\System32\curl.exe"
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & $curl -L --fail --retry 3 -A "Mozilla/5.0 (Windows NT 10.0; Win64; x64)" -o $IsoPath $IsoUrl 2>&1 |
        ForEach-Object { Write-Host "$_" }
    $code = $LASTEXITCODE
    if ($code -ne 0) {
        Write-Host "Primary server failed - trying the kernel.org mirror..." -ForegroundColor Yellow
        & $curl -L --fail --retry 3 -A "Mozilla/5.0 (Windows NT 10.0; Win64; x64)" -o $IsoPath $IsoMirror 2>&1 |
            ForEach-Object { Write-Host "$_" }
        $code = $LASTEXITCODE
    }
    $ErrorActionPreference = $prev
    if ($code -ne 0 -or -not (Test-Path $IsoPath)) {
        Write-Host "curl download failed - trying Invoke-WebRequest..." -ForegroundColor Yellow
        Invoke-WebRequest -Uri $IsoUrl -OutFile $IsoPath -UseBasicParsing
    }
}

function Test-Iso {
    if (-not (Test-Path $IsoPath)) { return $false }
    return ((Get-FileHash -Path $IsoPath -Algorithm SHA256).Hash.ToLower() -eq $IsoHash)
}

if (Test-Path $IsoPath) {
    Write-Host "ISO already in the kit folder - verifying it."
    if (-not (Test-Iso)) {
        Write-Host "That copy is incomplete or wrong (a stopped download leaves a partial file). Deleting it and downloading fresh." -ForegroundColor Yellow
        Remove-Item $IsoPath -Force
    }
}
if (-not (Test-Path $IsoPath)) { Get-Iso }
if (-not (Test-Iso)) {
    Write-Host "CHECKSUM MISMATCH - download is not Canonical's file. Aborting." -ForegroundColor Red
    Write-Host "expected $IsoHash"
    Write-Host "actual   $((Get-FileHash -Path $IsoPath -Algorithm SHA256).Hash.ToLower())"
    exit 1
}
Write-Host "Checksum OK - this is Canonical's Ubuntu 24.04.5.1." -ForegroundColor Green

Write-Host ""
Write-Host "=== Pick the USB stick to turn into the installer ===" -ForegroundColor Cyan
Get-Disk | Where-Object { $_.BusType -eq "USB" } |
    Format-Table Number, FriendlyName, @{n="SizeGB";e={[math]::Round($_.Size/1GB,1)}}, PartitionStyle
$diskNum = Read-Host "Type the disk NUMBER of the USB stick (blank to stop)"
if (-not $diskNum) { Write-Host "Stopped. Nothing was erased."; exit 0 }
$confirm = Read-Host "This ERASES disk $diskNum completely. Type ERASE to go on"
if ($confirm -ne "ERASE") { Write-Host "Stopped. Nothing was erased."; exit 0 }

$disk = Get-Disk -Number ([int]$diskNum)
if ($disk.BusType -ne "USB") { Write-Host "Disk $diskNum is not a USB disk. Stopped." -ForegroundColor Red; exit 1 }

Write-Host "Formatting disk $diskNum as FAT32 (UEFI boot)..."
Clear-Disk -Number ([int]$diskNum) -RemoveData -Confirm:$false
Initialize-Disk -Number ([int]$diskNum) -PartitionStyle GPT
$part = New-Partition -DiskNumber ([int]$diskNum) -UseMaximumSize -AssignDriveLetter
Format-Volume -Partition $part -FileSystem FAT32 -NewFileSystemLabel "UBUNTU" -Confirm:$false | Out-Null
$usb = "$($part.DriveLetter):"

Write-Host "Extracting the ISO onto the USB (7-Zip)..."
$sevenZip = "C:\Program Files\7-Zip\7z.exe"
if (-not (Test-Path $sevenZip)) { Write-Host "7-Zip not found at $sevenZip - install 7-Zip, then re-run." -ForegroundColor Red; exit 1 }
& $sevenZip x $IsoPath "-o$usb" -y | Out-Null

Write-Host "Adding the autoinstall seed files..."
Copy-Item (Join-Path $KitDir "autoinstall\user-data") (Join-Path $usb "user-data") -Force
Copy-Item (Join-Path $KitDir "autoinstall\meta-data") (Join-Path $usb "meta-data") -Force

Write-Host ""
Write-Host "==================================================" -ForegroundColor Green
Write-Host "  BOOT USB READY"
Write-Host "  1. Reboot and boot from the USB stick."
Write-Host "  2. The install runs itself EXCEPT one screen:"
Write-Host "     the disk screen. PICK THE EXTERNAL DRIVE."
Write-Host "     (It is set up to stop there on purpose, so the"
Write-Host "     Windows drive can never be picked by accident.)"
Write-Host "  3. After it boots into Linux, copy this kit folder"
Write-Host "     over and run:  bash bootstrap/run-once.sh"
Write-Host "==================================================" -ForegroundColor Green
