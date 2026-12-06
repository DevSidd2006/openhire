#!/usr/bin/env bash
# OpenHire — SSH tunnel to the private AWS RDS instance.
#
# Usage:
#   ./scripts/db-tunnel.sh /path/key.pem <EC2_IP> [local_port] [rds_host]
#
# Then in .env (host.docker.internal reaches the Docker host):
#   DATABASE_URL=postgresql://postgres:<pass>@host.docker.internal:5433/openhire?sslmode=require
#
# Keep this terminal open while the containers run. Ctrl+C closes the tunnel.
set -euo pipefail

KEY_PATH="${1:?usage: db-tunnel.sh <key.pem> <ec2-host> [local-port] [rds-host]}"
EC2_HOST="${2:?usage: db-tunnel.sh <key.pem> <ec2-host> [local-port] [rds-host]}"
LOCAL_PORT="${3:-5433}"
RDS_HOST="${4:-openhire-db.c7a4gyiees6b.ap-south-1.rds.amazonaws.com}"
EC2_USER="${EC2_USER:-ubuntu}"

echo "Tunnel: localhost:${LOCAL_PORT} -> ${RDS_HOST}:5432 via ${EC2_USER}@${EC2_HOST}"
echo "Keep this terminal open. Ctrl+C to stop."

exec ssh -i "$KEY_PATH" -N -o ExitOnForwardFailure=yes \
    -L "${LOCAL_PORT}:${RDS_HOST}:5432" "${EC2_USER}@${EC2_HOST}"
