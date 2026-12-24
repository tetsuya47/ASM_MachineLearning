param(
    [ValidateSet("register", "status", "start", "stop", "unregister")]
    [string]$Action = "status"
)

$ErrorActionPreference = "Stop"
$TaskName = "ASM_DNSE_Microstructure_Collector"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$PythonExe = (Get-Command python).Source
$CliScript = Join-Path $RepoRoot "scripts\collect_dnse_microstructure.py"

switch ($Action) {
    "register" {
        $TaskAction = New-ScheduledTaskAction `
            -Execute $PythonExe `
            -Argument "-B `"$CliScript`" --session-auto" `
            -WorkingDirectory $RepoRoot

        $DailyTrigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday,Tuesday,Wednesday,Thursday,Friday -At "08:55"
        $CurrentUser = "$env:USERDOMAIN\$env:USERNAME"
        $LogonTrigger = New-ScheduledTaskTrigger -AtLogOn -User $CurrentUser

        $Settings = New-ScheduledTaskSettingsSet `
            -AllowStartIfOnBatteries `
            -DontStopIfGoingOnBatteries `
            -StartWhenAvailable `
            -MultipleInstances IgnoreNew `
            -ExecutionTimeLimit (New-TimeSpan -Hours 7) `
            -RestartCount 3 `
            -RestartInterval (New-TimeSpan -Minutes 2)

        Register-ScheduledTask `
            -TaskName $TaskName `
            -Action $TaskAction `
            -Trigger @($DailyTrigger, $LogonTrigger) `
            -Settings $Settings `
            -User $CurrentUser `
            -Description "DNSE Microstructure Research Collector (Mon-Fri 08:55-15:05 ICT + AtLogOn recovery, isolated research SQLite)" `
            -Force | Out-Null

        Write-Output "REGISTERED: $TaskName"
        Get-ScheduledTask -TaskName $TaskName | Select-Object TaskName, State | Format-List
    }
    "status" {
        $task = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
        if ($null -eq $task) {
            Write-Output "TASK_NOT_REGISTERED: $TaskName"
        } else {
            $info = Get-ScheduledTaskInfo -TaskName $TaskName
            [PSCustomObject]@{
                TaskName       = $task.TaskName
                State          = $task.State.ToString()
                LastRunTime    = $info.LastRunTime
                LastTaskResult = $info.LastTaskResult
                NextRunTime    = $info.NextRunTime
            } | Format-List
        }
        & $PythonExe -B $CliScript --status
    }
    "start" {
        Start-ScheduledTask -TaskName $TaskName
        Write-Output "STARTED: $TaskName"
    }
    "stop" {
        Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
        & $PythonExe -B $CliScript --stop
    }
    "unregister" {
        Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
        & $PythonExe -B $CliScript --stop | Out-Null
        Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
        Write-Output "UNREGISTERED: $TaskName"
    }
}
