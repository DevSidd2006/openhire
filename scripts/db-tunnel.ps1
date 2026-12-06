# OpenHire — SSH tunnel to the private AWS RDS instance.
#
# RDS in a VPC has no public endpoint (by design). This forwards a local port
# through the EC2 app server so containers on this machine can reach it:
#
#   .\scripts\db-tunnel.ps1 -KeyPath C:\path\key.pem -Ec2Host 3.20.183.63
#
# Then in .env (note host.docker.internal, which reaches the Docker host):
#
#   DATABASE_URL=postgresql://postgres:<pass>@host.docker.internal:5433/openhire?sslmode=require
#
# Leave this window open while the containers run. Ctrl+C closes the tunnel.

param(
    [Parameter(Mandatory = $true)][string]$KeyPath,
    [Parameter(Mandatory = $true)][string]$Ec2Host,
    [string]$RdsHost = "openhire-db.c7a4gyiees6b.ap-south-1.rds.amazonaws.com",
    [int]$LocalPort = 5433,
    [string]$Ec2User = "ubuntu"
)

if (-not (Test-Path $KeyPath)) {
    Write-Error "Key file not found: $KeyPath"
    exit 1
}

Write-Host "Tunnel: localhost:$LocalPort -> ${RdsHost}:5432 via $Ec2User@$Ec2Host"
Write-Host "Keep this window open. Ctrl+C to stop."

ssh -i $KeyPath -N -o ExitOnForwardFailure=yes `
    -L "${LocalPort}:${RdsHost}:5432" "$Ec2User@$Ec2Host"
