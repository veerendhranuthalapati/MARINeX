# Prevent idle system sleep while a given process is alive (SetThreadExecutionState;
# no power-setting changes; released automatically when this script exits).
param([Parameter(Mandatory = $true)][int]$WatchPid)
Add-Type -Namespace Win32 -Name Power -MemberDefinition @'
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
'@
$ES_CONTINUOUS = [uint32]2147483648; $ES_SYSTEM_REQUIRED = [uint32]1
while (Get-Process -Id $WatchPid -ErrorAction SilentlyContinue) {
    [void][Win32.Power]::SetThreadExecutionState($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED)
    Start-Sleep -Seconds 60
}
[void][Win32.Power]::SetThreadExecutionState($ES_CONTINUOUS)
