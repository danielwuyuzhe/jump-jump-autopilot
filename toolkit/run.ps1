param([switch]$Live,[int]$MaxJumps=1)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
if ($Live) { python '00_总控台/integration/run_live.py' --live --max-jumps $MaxJumps }
else { python '00_总控台/integration/run_live.py' --max-jumps $MaxJumps }
