# One-use local Phase 1.4 launcher. No credential entry, response files or auth.
[CmdletBinding()]
param([switch]$LoadDotEnv, [switch]$CheckOnly)

$ErrorActionPreference = 'Stop'
$VerbosePreference = 'SilentlyContinue'
$DebugPreference = 'SilentlyContinue'
Set-PSDebug -Off

$root = Split-Path -Parent $PSScriptRoot
$workerPath = Join-Path $PSScriptRoot 'dnse_phase_1_4_smoke.py'
$names = @('DNSE_API_KEY', 'DNSE_API_SECRET')
$validationNames = @(
    'http_status', 'adapter_validation', 'response_schema', 'timestamps_and_bounds',
    'ohlc', 'volume', 'duplicate_timestamps', 'duplicate_trading_dates',
    'provenance', 'record_and_page_limits', 'unknown_metadata_preserved'
)
$safeErrorCodes = @(
    'NONE', 'CREDENTIALS_MISSING', 'CREDENTIALS_INVALID', 'AUTHENTICATION_FAILED',
    'PERMISSION_DENIED', 'RATE_LIMITED', 'TIMEOUT', 'PROVIDER_UNAVAILABLE',
    'RESPONSE_INVALID', 'RECORD_LIMIT_EXCEEDED', 'PAGINATION_INVALID',
    'RESPONSE_TOO_LARGE', 'REQUEST_REJECTED', 'VALIDATION_FAILED', 'SCOPE_REJECTED',
    'REQUEST_BUDGET_EXCEEDED', 'INVALID_HTTP_STATUS', 'UNEXPECTED_ERROR',
    'LIVE_NOT_REQUESTED', 'ZERO_RECORDS'
)
$diagnosticContracts = @{
    'OA-003' = @{
        state = 'ALLOWLISTED'
        message = 'DNSE reported a documented OHLC request error.'
    }
    'OA-400' = @{
        state = 'ALLOWLISTED'
        message = 'DNSE reported a documented request error.'
    }
    'OA-401' = @{
        state = 'ALLOWLISTED'
        message = 'DNSE reported a documented authorization response.'
    }
    'UNRECOGNIZED' = @{
        state = 'SUPPRESSED'
        message = 'DNSE returned an error; diagnostic details were suppressed.'
    }
    'UNAVAILABLE' = @{
        state = 'UNAVAILABLE'
        message = 'DNSE error details are unavailable.'
    }
}
$fallback = [ordered]@{
    credential_configured = 'NO'
    api_authenticated = 'NO'
    api_smoke_test = 'NOT_RUN'
    http_status = @()
    records_received = 0
    validation = [ordered]@{}
    error_code = 'LOCAL_RUNTIME_ERROR'
    dnse_error_code = 'UNAVAILABLE'
    diagnostic_message = 'DNSE error details are unavailable.'
    diagnostic_state = 'UNAVAILABLE'
}
foreach ($name in $validationNames) { $fallback.validation[$name] = 'NOT_RUN' }
$process = $null
$workerStarted = $false
$loadedPair = $null

try {
    if ($LoadDotEnv -and $CheckOnly) { throw 'INVALID_MODE' }
    if ($LoadDotEnv) {
        # This branch is run by Owner in local PowerShell, never by Codex.
        $envPath = Join-Path $root '.env'
        if (-not [IO.File]::Exists($envPath)) { throw 'DOTENV_NOT_FOUND' }
        & git -C $root check-ignore -q --no-index -- .env 2>$null
        if ($LASTEXITCODE -ne 0) { throw 'DOTENV_NOT_IGNORED' }
        $tracked = & git -C $root ls-files -- .env 2>$null
        if ($LASTEXITCODE -ne 0) { throw 'GIT_CHECK_FAILED' }
        if (-not [string]::IsNullOrWhiteSpace(($tracked -join ''))) { throw 'DOTENV_TRACKED' }
        $loadedPair = @{}
        foreach ($line in [IO.File]::ReadAllLines($envPath)) {
            $match = [regex]::Match($line, '^\s*(?:export\s+)?(DNSE_API_KEY|DNSE_API_SECRET)\s*=(.*)$')
            if (-not $match.Success) { continue }
            $name = $match.Groups[1].Value
            if ($loadedPair.ContainsKey($name)) { throw 'DOTENV_INVALID' }
            $value = $match.Groups[2].Value.Trim()
            if ($value.StartsWith('"') -or $value.StartsWith("'")) {
                $quote = $value.Substring(0, 1)
                if ($value.Length -lt 2 -or -not $value.EndsWith($quote)) { throw 'DOTENV_INVALID' }
                $value = $value.Substring(1, $value.Length - 2)
                if ($value.Contains($quote)) { throw 'DOTENV_INVALID' }
            } elseif ($value.EndsWith('"') -or $value.EndsWith("'")) {
                throw 'DOTENV_INVALID'
            }
            if ([string]::IsNullOrWhiteSpace($value) -or $value -ne $value.Trim() -or
                $value.IndexOf([char]0) -ge 0 -or $value.Contains([char]13) -or
                $value.Contains([char]10)) { throw 'DOTENV_INVALID' }
            $loadedPair[$name] = $value
        }
        if ($loadedPair.Count -ne 2) { throw 'DOTENV_INVALID' }
        # Parse the complete pair before changing either process environment var.
        foreach ($name in $names) {
            [Environment]::SetEnvironmentVariable($name, $loadedPair[$name], 'Process')
        }
        $value = $null
        $line = $null
        $match = $null
        $loadedPair.Clear()
    }

    $present = $true
    foreach ($name in $names) {
        if ([string]::IsNullOrWhiteSpace([Environment]::GetEnvironmentVariable($name, 'Process'))) {
            $present = $false
        }
    }
    $fallback.credential_configured = if ($present) { 'YES' } else { 'NO' }
    if ($CheckOnly) {
        $fallback.error_code = 'CHECK_ONLY'
        $fallback | ConvertTo-Json -Depth 4 -Compress
        return
    }
    if (-not $present) {
        $fallback.error_code = 'CREDENTIALS_MISSING'
        $fallback | ConvertTo-Json -Depth 4 -Compress
        return
    }

    # Isolated stdlib worker; resolve python.exe instead of leaving a py.exe
    # launcher alive when enforcing the deadline. All output stays in memory.
    $pythonPath = & py -3.12 -I -S -X utf8 -B -c 'import sys; print(sys.executable)' 2>$null
    if ($LASTEXITCODE -ne 0 -or @($pythonPath).Count -ne 1 -or
        -not [IO.File]::Exists([string]$pythonPath)) { throw 'PYTHON_UNAVAILABLE' }
    $info = [Diagnostics.ProcessStartInfo]::new()
    $info.FileName = [string]$pythonPath
    $info.Arguments = '-I -S -X utf8 -B ' + [char]34 + $workerPath + [char]34 + ' --live'
    $info.WorkingDirectory = $root
    $info.UseShellExecute = $false
    $info.CreateNoWindow = $true
    $info.RedirectStandardOutput = $true
    $info.RedirectStandardError = $true
    $info.StandardOutputEncoding = [Text.Encoding]::UTF8
    $info.StandardErrorEncoding = [Text.Encoding]::UTF8
    $process = [Diagnostics.Process]::new()
    $process.StartInfo = $info
    if (-not $process.Start()) { throw 'WORKER_START_FAILED' }
    $workerStarted = $true
    $fallback.api_smoke_test = 'FAIL'
    $fallback.records_received = $null
    $stdoutTask = $process.StandardOutput.ReadToEndAsync()
    $stderrTask = $process.StandardError.ReadToEndAsync()
    if (-not $process.WaitForExit(35000)) {
        $process.Kill()
        [void]$process.WaitForExit(5000)
        $fallback.api_smoke_test = 'FAIL'
        $fallback.records_received = $null
        $fallback.error_code = 'PROCESS_DEADLINE_EXCEEDED'
        $fallback | ConvertTo-Json -Depth 4 -Compress
        return
    }
    $stdout = $stdoutTask.GetAwaiter().GetResult()
    [void]$stderrTask.GetAwaiter().GetResult()
    $summary = $stdout | ConvertFrom-Json -ErrorAction Stop
    $expected = @('credential_configured', 'api_authenticated', 'api_smoke_test',
                  'http_status', 'records_received', 'validation', 'error_code',
                  'dnse_error_code', 'diagnostic_message', 'diagnostic_state')
    if (@($summary.PSObject.Properties).Count -ne $expected.Count) { throw 'INVALID_WORKER_OUTPUT' }
    foreach ($name in $expected) {
        if ($null -eq $summary.PSObject.Properties[$name]) { throw 'INVALID_WORKER_OUTPUT' }
    }
    if ($summary.credential_configured -notin @('YES', 'NO') -or
        $summary.api_authenticated -notin @('YES', 'NO') -or
        $summary.api_smoke_test -notin @('PASS', 'FAIL', 'NOT_RUN', 'NOT_PASS') -or
        $summary.error_code -notin $safeErrorCodes) { throw 'INVALID_WORKER_OUTPUT' }
    if ($summary.dnse_error_code -notin $diagnosticContracts.Keys -or
        $summary.diagnostic_state -notin @('ALLOWLISTED', 'SUPPRESSED', 'UNAVAILABLE') -or
        $summary.diagnostic_message -isnot [string]) { throw 'INVALID_WORKER_OUTPUT' }
    $diagnosticContract = $diagnosticContracts[[string]$summary.dnse_error_code]
    if ($summary.diagnostic_state -cne $diagnosticContract.state -or
        $summary.diagnostic_message -cne $diagnosticContract.message) {
        throw 'INVALID_WORKER_OUTPUT'
    }
    $documentedDiagnosticStatuses = @{
        'OA-003' = 400
        'OA-400' = 400
        'OA-401' = 401
    }
    if ($summary.diagnostic_state -eq 'ALLOWLISTED' -and
        $summary.http_status -notcontains $documentedDiagnosticStatuses[[string]$summary.dnse_error_code]) {
        throw 'INVALID_WORKER_OUTPUT'
    }
    if ($summary.http_status -isnot [array] -or $summary.http_status.Count -gt 2) { throw 'INVALID_WORKER_OUTPUT' }
    foreach ($status in $summary.http_status) {
        if (($status -isnot [int] -and $status -isnot [long]) -or
            $status -lt 100 -or $status -gt 599) { throw 'INVALID_WORKER_OUTPUT' }
    }
    if ($null -ne $summary.records_received -and
        (($summary.records_received -isnot [int] -and $summary.records_received -isnot [long]) -or
         $summary.records_received -lt 0 -or $summary.records_received -gt 1000000)) {
        throw 'INVALID_WORKER_OUTPUT'
    }
    if (@($summary.validation.PSObject.Properties).Count -ne $validationNames.Count) { throw 'INVALID_WORKER_OUTPUT' }
    foreach ($name in $validationNames) {
        if ($null -eq $summary.validation.PSObject.Properties[$name] -or
            $summary.validation.$name -notin @('PASS', 'FAIL', 'NOT_RUN')) { throw 'INVALID_WORKER_OUTPUT' }
    }
    if (($summary.api_smoke_test -eq 'PASS') -ne ($process.ExitCode -eq 0)) { throw 'INVALID_WORKER_OUTPUT' }
    # Relay only the schema-checked summary; never stderr or unparsed stdout.
    $summary | ConvertTo-Json -Depth 4 -Compress
}
catch {
    # Error text can include input. Never emit it, its repr, or an ErrorRecord.
    $localCodes = @(
        'INVALID_MODE', 'DOTENV_NOT_FOUND', 'DOTENV_NOT_IGNORED', 'DOTENV_TRACKED',
        'GIT_CHECK_FAILED', 'DOTENV_INVALID', 'PYTHON_UNAVAILABLE',
        'WORKER_START_FAILED', 'INVALID_WORKER_OUTPUT'
    )
    if ($_.Exception.Message -in $localCodes) { $fallback.error_code = $_.Exception.Message }
    $fallback | ConvertTo-Json -Depth 4 -Compress
}
finally {
    if ($null -ne $loadedPair) { $loadedPair.Clear() }
    if ($null -ne $process) {
        try {
            if ($workerStarted -and -not $process.HasExited) { $process.Kill() }
            $process.Dispose()
        } catch { }
    }
}
