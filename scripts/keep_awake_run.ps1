param(
    [string]$Command
)

$code = @"
using System;
using System.Runtime.InteropServices;
public class SleepUtil {
    [DllImport("kernel32.dll", CharSet = CharSet.Auto, SetLastError = true)]
    public static extern uint SetThreadExecutionState(uint esFlags);
}
"@

try {
    Add-Type -TypeDefinition $code -ErrorAction SilentlyContinue
} catch {}

$ES_CONTINUOUS = [System.Convert]::ToUInt32("80000000", 16)
$ES_SYSTEM_REQUIRED = [System.Convert]::ToUInt32("00000001", 16)
$ES_AWAYMODE = [System.Convert]::ToUInt32("00000040", 16)

[SleepUtil]::SetThreadExecutionState($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED -bor $ES_AWAYMODE)
Write-Host "[System] Keep-awake active: Windows Sleep suppressed during training run."

try {
    Invoke-Expression $Command
} finally {
    # ES_CONTINUOUS to restore normal power management
    [SleepUtil]::SetThreadExecutionState($ES_CONTINUOUS)
    Write-Host "[System] Keep-awake released: Normal power management restored."
}
