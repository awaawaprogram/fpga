#!/bin/bash

# AGFI IDs
#AGFI_ID="agfi-0f9c67de86c363dd1" # Input image size 416x416
#AGFI_DESC="416x416 input"
AGFI_ID="agfi-00845f2ba9513426c" # Input image size 224x224
AGFI_DESC="224x224 input"

CURRENT_USER=$(whoami)

# Function: Check if required FPGA commands exist
check_commands() {
  local cmds=("fpga-describe-local-image" "fpga-load-local-image" "fpga-clear-local-image")
  for cmd in "${cmds[@]}"; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
      echo "ERROR: Required command '$cmd' not found. Please install FPGA Management Tools."
      return 1
    fi
  done
  return 0
}

# Function: Get currently loaded AFI ID, or empty string if none
get_current_afi() {
  local afi
  afi=$(sudo fpga-describe-local-image -S 0 -R 2>/dev/null | awk '$1 == "AFI" {print $3}' | grep ^agfi- || true)
  echo "$afi"
}

# Function: Clear current AFI slot
clear_afi() {
  echo "Clearing AFI slot 0..."
  sudo fpga-clear-local-image -S 0
  local ret=$?
  if [ $ret -ne 0 ]; then
    echo "Failed to clear AFI slot"
    return $ret
  fi
  echo "AFI slot cleared. Waiting for reset..."
  sleep 5  # increased delay for reliability
  return 0
}

# Function: Load AFI with retry logic (max 3 tries)
load_afi() {
  local afi_id="$1"
  local attempts=0
  local max_attempts=3
  local success=1

  while [ $attempts -lt $max_attempts ]; do
    echo "Loading AFI: $afi_id (Attempt $((attempts + 1))/$max_attempts)..."
    sudo fpga-load-local-image -S 0 -I "$afi_id"
    if [ $? -eq 0 ]; then
      echo "AFI loaded successfully."
      success=0
      break
    else
      echo "AFI load failed, retrying after 3 seconds..."
      sleep 3
    fi
    attempts=$((attempts + 1))
  done

  if [ $success -ne 0 ]; then
    echo "Failed to load AFI after $max_attempts attempts."
  fi
  return $success
}

# Function: Load XDMA driver if not present
load_xdma_driver() {
  if ! lsmod | grep -q xdma; then
    echo "Loading XDMA driver..."
    sudo insmod ~/dma_ip_drivers/XDMA/linux-kernel/xdma/xdma.ko
    local ret=$?
    if [ $ret -ne 0 ]; then
      echo "Failed to load XDMA driver."
      return $ret
    fi
    echo "XDMA driver loaded."
  else
    echo "XDMA driver already loaded."
  fi
  return 0
}

# Function: Correct permissions for XDMA device
fix_permissions() {
  sudo chmod 666 /dev/xdma0_* 2>/dev/null
  if [ $? -ne 0 ]; then
    echo "Warning: Could not change permissions of /dev/xdma0_*, please check manually."
  else
    echo "XDMA device permissions updated (chmod 666)."
  fi
}

# Main execution flow

echo "Requested AGFI: $AGFI_ID ($AGFI_DESC)"

check_commands || exit 1

CURRENT_AGFI=$(get_current_afi)
echo "Currently loaded AFI: ${CURRENT_AGFI:-None}"

if [ -z "$CURRENT_AGFI" ]; then
    echo "No AFI loaded. Proceeding to load $AGFI_ID..."
elif [ "$CURRENT_AGFI" == "$AGFI_ID" ]; then
    echo "Requested AFI is already loaded. Skipping reload."
else
    echo "Different AFI ($CURRENT_AGFI) detected. Clearing slot before loading new AFI..."
    clear_afi || exit 2
fi

if [ "$CURRENT_AGFI" != "$AGFI_ID" ]; then
    load_afi "$AGFI_ID" || exit 3
fi

load_xdma_driver || exit 4
fix_permissions

echo "FPGA and XDMA setup complete."
exit 0
