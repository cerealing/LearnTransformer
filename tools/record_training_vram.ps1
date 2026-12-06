param(
    [Parameter(Mandatory)][int]$WorkerId,
    [Parameter(Mandatory)][ValidateSet('pretrain', 'sft')][string]$Phase,
    [Parameter(Mandatory)][string]$Directory,
    [string]$TrainingLog,
    [int]$IntervalSeconds = 2
)

$ErrorActionPreference = 'Stop'
$start = [DateTimeOffset]::Now
$name = "$Phase-wddm-$($start.ToString('yyyyMMdd-HHmmss'))-$WorkerId"
$summaryFile = Join-Path $Directory "$name.json"
$csvFile = Join-Path $Directory "$name.csv"
$temp = "$summaryFile.tmp"
$prefix = "pid_${WorkerId}_"
$summary = [ordered]@{
    phase = $Phase
    pid = $WorkerId
    started = $start.ToString('o')
    last_sample = $null
    finished = $null
    sample_count = 0
    interval_seconds = $IntervalSeconds
    peak_process_dedicated_bytes = $null
    peak_process_shared_bytes = $null
    peak_adapter_dedicated_bytes = $null
    peak_adapter_shared_bytes = $null
    peak_cuda_allocated_log_gib = $null
    peak_cuda_reserved_log_gib = $null
    samples_file = $csvFile
}

function Update-CudaLog($lines) {
    foreach ($line in $lines) {
        if ($line -match 'peak ([\d.]+) GB \(reserved ([\d.]+) of') {
            $summary.peak_cuda_allocated_log_gib = [math]::Max([double]$summary.peak_cuda_allocated_log_gib, [double]$Matches[1])
            $summary.peak_cuda_reserved_log_gib = [math]::Max([double]$summary.peak_cuda_reserved_log_gib, [double]$Matches[2])
        }
    }
}

function Write-Summary {
    [IO.File]::WriteAllText($temp, ($summary | ConvertTo-Json), [Text.UTF8Encoding]::new($false))
    Move-Item -LiteralPath $temp -Destination $summaryFile -Force
}

if ($TrainingLog -and (Test-Path -LiteralPath $TrainingLog)) {
    Update-CudaLog (Get-Content -LiteralPath $TrainingLog)
}
$process = Get-Process -Id $WorkerId -ErrorAction SilentlyContinue
try {
    while ($process -and -not $process.HasExited) {
        try {
            $gpu = Get-CimInstance -ClassName Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory `
                -Filter "Name LIKE '$prefix%'" | Sort-Object DedicatedUsage -Descending | Select-Object -First 1
            if ($gpu) {
                $adapterName = $gpu.Name.Substring($prefix.Length)
                $adapter = Get-CimInstance -ClassName Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory `
                    -Filter "Name = '$adapterName'"
                $adapterDedicated = $null
                $adapterShared = $null
                if ($adapter) {
                    $adapterDedicated = [long]$adapter.DedicatedUsage
                    $adapterShared = [long]$adapter.SharedUsage
                }
                $reading = [ordered]@{
                    timestamp = [DateTimeOffset]::Now.ToString('o')
                    adapter = $adapterName
                    process_dedicated_bytes = [long]$gpu.DedicatedUsage
                    process_shared_bytes = [long]$gpu.SharedUsage
                    adapter_dedicated_bytes = $adapterDedicated
                    adapter_shared_bytes = $adapterShared
                }
                [PSCustomObject]$reading | Export-Csv -LiteralPath $csvFile -Append -NoTypeInformation -Encoding UTF8
                foreach ($field in 'process_dedicated_bytes','process_shared_bytes','adapter_dedicated_bytes','adapter_shared_bytes') {
                    if ($null -ne $reading[$field]) {
                        $peak = "peak_$field"
                        $summary[$peak] = [math]::Max([long]$summary[$peak], [long]$reading[$field])
                    }
                }
                $summary.sample_count++
                $summary.last_sample = $reading.timestamp
            }
        } catch {
            Write-Warning "GPU memory sample failed. $($_.Exception.Message)"
        }
        if ($TrainingLog -and (Test-Path -LiteralPath $TrainingLog)) {
            Update-CudaLog (Get-Content -LiteralPath $TrainingLog -Tail 20)
        }
        Write-Summary
        Start-Sleep -Seconds $IntervalSeconds
    }
} finally {
    $summary.finished = [DateTimeOffset]::Now.ToString('o')
    if ($TrainingLog -and (Test-Path -LiteralPath $TrainingLog)) {
        Update-CudaLog (Get-Content -LiteralPath $TrainingLog -Tail 20)
    }
    Write-Summary
}
