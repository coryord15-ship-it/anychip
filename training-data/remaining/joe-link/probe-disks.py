import subprocess, json
ps = r'''
$disks = Get-Disk | ForEach-Object {
  $d = $_
  $parts = Get-Partition -DiskNumber $d.Number -ErrorAction SilentlyContinue | ForEach-Object {
    $vol = $null
    try { $vol = Get-Volume -Partition $_ -ErrorAction SilentlyContinue } catch {}
    [pscustomobject]@{
      letter = "$($_.DriveLetter)"
      sizeGB = [math]::Round($_.Size/1GB,1)
      type = "$($_.Type)"
      fs = if ($vol) { "$($vol.FileSystem)" } else { "" }
      freeGB = if ($vol -and $vol.Size -gt 0) { [math]::Round($vol.SizeRemaining/1GB,1) } else { $null }
      label = if ($vol) { "$($vol.FileSystemLabel)" } else { "" }
    }
  }
  [pscustomobject]@{
    number = $d.Number
    name = "$($d.FriendlyName)"
    bus = "$($d.BusType)"
    sizeGB = [math]::Round($d.Size/1GB,1)
    style = "$($d.PartitionStyle)"
    partitions = @($parts)
  }
}
$disks | ConvertTo-Json -Depth 4
'''
r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=120)
print(r.stdout[-6000:] if r.stdout else r.stderr[-1500:])
