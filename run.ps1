# OSPI Local Terminal Launcher Script
Set-Location -Path $PSScriptRoot

Write-Host "========================================================" -ForegroundColor Cyan
Write-Host "   OSPI - Local Purchase Intelligence CLI Launcher     " -ForegroundColor Cyan
Write-Host "========================================================" -ForegroundColor Cyan
Write-Host ""

py -3 -m src.cli
