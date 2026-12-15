#!/usr/bin/env bash
set -euo pipefail

SERVICE_NAME="${1:-img2txt}"
DEPLOY_HOST="${DEPLOY_HOST:-server}"
REMOTE_FRONT_CONTROLLER="${REMOTE_FRONT_CONTROLLER:-/home/andrea/podmans/front-controller}"

printf -v REMOTE_SERVICE_NAME '%q' "${SERVICE_NAME}"
printf -v REMOTE_CONTROLLER '%q' "${REMOTE_FRONT_CONTROLLER}"
ssh "${DEPLOY_HOST}" "cd ${REMOTE_CONTROLLER} && ./update-service.sh ${REMOTE_SERVICE_NAME}"

printf 'Updated service %s on %s\n' "${SERVICE_NAME}" "${DEPLOY_HOST}"
