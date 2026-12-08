#!/usr/bin/env bash
# Reads .env, strips surrounding quotes and (re)creates the Kubernetes secrets used by
# piping-roundtable-deployment.yaml. Nothing is written to disk.
# Usage: ./create-k8s-secrets.sh [namespace] [env-file]
set -euo pipefail

namespace="${1:-services}"
env_file="${2:-$(dirname "$0")/.env}"

declare -A values
while IFS= read -r line || [[ -n "$line" ]]; do
  line="${line%$'\r'}"
  [[ "$line" =~ ^[[:space:]]*([A-Za-z_][A-Za-z0-9_]*)[[:space:]]*=[[:space:]]*(.*)$ ]] || continue
  key="${BASH_REMATCH[1]}"
  value="${BASH_REMATCH[2]}"
  value="${value%"${value##*[![:space:]]}"}"
  if [[ "$value" =~ ^\"(.*)\"$ || "$value" =~ ^\'(.*)\'$ ]]; then
    value="${BASH_REMATCH[1]}"
  fi
  values[$key]="$value"
done < "$env_file"

azure_keys=(
  AZURE_OPENAI_ENDPOINT AZURE_OPENAI_API_KEY AZURE_OPENAI_DEPLOYMENT_NAME
  AZURE_OPENAI_DEPLOYMENT_EMBEDDINGS AZURE_OPENAI_API_VERSION
)
literals=()
for key in "${azure_keys[@]}"; do
  [[ -n "${values[$key]:-}" ]] || { echo "Missing in $env_file: $key" >&2; exit 1; }
  literals+=("--from-literal=$key=${values[$key]}")
done

kubectl -n "$namespace" create secret generic piping-roundtable-azure-openai "${literals[@]}" \
  --dry-run=client -o yaml | kubectl apply -f -
