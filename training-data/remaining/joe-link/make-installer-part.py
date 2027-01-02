import subprocess, json
ps = r'''
$ErrorActionPreference = "Stop"
$disk = Get-Disk -Number 2
if ($disk.FriendlyName -notmatch "SanDisk") { throw "Disk 2 is not the SanDisk - refusing" }
$free = (Get-Disk -Number 2).AllocatedSize
$diskObj = Get-Disk -Number 2
$unalloc = $diskObj.Size - $diskObj.AllocatedSize
Write-Output "unallocated_bytes=$unalloc"
if ($unalloc -lt 15GB) { throw "Less than 15 GB unallocated on the SanDisk - refusing" }
$part = New-Partition -DiskNumber 2 -UseMaximumSize -AssignDriveLetter
Format-Volume -Partition $part -FileSystem FAT32 -NewFileSystemLabel "UBUNTU" -Confirm:$false | Out-Null
$v = Get-Volume -Partition $part
[pscustomobject]@{ letter = "$($part.DriveLetter)"; sizeGB = [math]::Round($part.Size/1GB,2); fs = "$($v.FileSystem)"; label = "$($v.FileSystemLabel)" } | ConvertTo-Json
'''
r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=300)
print("rc", r.returncode)
print((r.stdout or "")[-1500:])
print((r.stderr or "")[-800:])
