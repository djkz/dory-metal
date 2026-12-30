#!/usr/bin/env bash
# End-to-end assertion suite for dory-metal:
#   1. Isolated 0-KV Home Hub encode -> query (v1) -> online update -> query (v2) -> <IDK>
#   2. Anti-slop filter (`dory-metal deslop`)
set -euo pipefail

BIN="${1:-/Users/tima/ai/engines/dory-metal/target/release/dory-metal}"
MODEL="${2:-/Users/tima/ai/model_zoo/marlin-4b-dory/marlin-4b-dory-q8_0.gguf}"
LORA="${3:-/Users/tima/ai/model_zoo/marlin-4b-dory/m1c_best.dorylora}"

TMPDIR="$(mktemp -d /tmp/dory_e2e_XXXXXX)"
trap 'rm -rf "$TMPDIR"' EXIT

assert_eq() {
  local label="$1" got="$2" exp="$3"
  if [[ "$got" != "$exp" ]]; then
    echo "FAIL [$label]: got='$got', expected='$exp'" >&2
    exit 1
  fi
  echo "  PASS [$label]: $got"
}

echo "=== 1. ZERO-KV HOME HUB CARTRIDGE: ENCODE -> RECALL -> UPDATE -> RECALL -> IDK ==="
BRIEF_V1=$'Home Hub profile — archive these exact settings:\nAlias CozyLights refers to FloorLamp. For FloorLamp, the shortcut is LivingRoomDim25. For NightMusic, the artist is Boards of Canada. For NightThermostat, the temperature is 67 F.'
BRIEF_V2=$'Home Hub update:\nFor NightThermostat, the temperature is now 64 F.'

"$BIN" encode-cart --model "$MODEL" --lora "$LORA" --out "$TMPDIR/home_v1.dorycart" --loops 2 --text "$BRIEF_V1"

OUT1="$("$BIN" run --model "$MODEL" --lora "$LORA" --cartridge "$TMPDIR/home_v1.dorycart" --loops 2 --max-tokens 16 \
  --prompt "From memory only, what is the temperature for NightThermostat? Reply with just the value or <IDK>." 2>/dev/null | tr -d '\r\n')"
assert_eq "v1 NightThermostat" "$OUT1" "67 F"

OUT2="$("$BIN" run --model "$MODEL" --lora "$LORA" --cartridge "$TMPDIR/home_v1.dorycart" --loops 2 --max-tokens 16 \
  --prompt "From memory only, what is the shortcut for CozyLights? Reply with just the value or <IDK>." 2>/dev/null | tr -d '\r\n')"
assert_eq "v1 2-hop CozyLights" "$OUT2" "LivingRoomDim25"

OUT3="$("$BIN" run --model "$MODEL" --lora "$LORA" --cartridge "$TMPDIR/home_v1.dorycart" --loops 2 --max-tokens 16 \
  --prompt "From memory only, what is the temperature for GarageHeater? Reply with just the value or <IDK>." 2>/dev/null | tr -d '\r\n')"
assert_eq "v1 unknown GarageHeater" "$OUT3" "<IDK>"

"$BIN" update-cart --model "$MODEL" --lora "$LORA" --in "$TMPDIR/home_v1.dorycart" --out "$TMPDIR/home_v2.dorycart" --loops 2 --text "$BRIEF_V2"

OUT4="$("$BIN" run --model "$MODEL" --lora "$LORA" --cartridge "$TMPDIR/home_v2.dorycart" --loops 2 --max-tokens 16 \
  --prompt "From memory only, what is the temperature for NightThermostat? Reply with just the value or <IDK>." 2>/dev/null | tr -d '\r\n')"
assert_eq "v2 updated NightThermostat" "$OUT4" "64 F"

OUT5="$("$BIN" run --model "$MODEL" --lora "$LORA" --cartridge "$TMPDIR/home_v2.dorycart" --loops 2 --max-tokens 16 \
  --prompt "From memory only, what is the temperature for GarageHeater? Reply with just the value or <IDK>." 2>/dev/null | tr -d '\r\n')"
assert_eq "v2 still-unknown GarageHeater" "$OUT5" "<IDK>"

OUT6="$("$BIN" run --model "$MODEL" --lora "$LORA" --cartridge "$TMPDIR/home_v2.dorycart" --loops 2 --max-tokens 16 --spec-lookup \
  --prompt "From memory only, what is the temperature for NightThermostat? Reply with just the value or <IDK>." 2>/dev/null | tr -d '\r\n')"
assert_eq "v2 spec-lookup NightThermostat" "$OUT6" "64 F"

OUT7="$("$BIN" run --model "$MODEL" --lora "$LORA" --cartridge "$TMPDIR/home_v2.dorycart" --loops 2 --max-tokens 16 --spec-lookup \
  --prompt "From memory only, what is the temperature for GarageHeater? Reply with just the value or <IDK>." 2>/dev/null | tr -d '\r\n')"
assert_eq "v2 spec-lookup unknown GarageHeater" "$OUT7" "<IDK>"

echo ""
echo "=== 2. ANTI-SLOP FILTER (dory-metal deslop --spec-lookup vs scalar) ==="
SLOP_IN=$'Let'\''s dive in! This isn'\''t just a faster inference engine — it'\''s a paradigm-shifting game-changer that serves as a testament to modern Apple Silicon engineering!\n- **Blazing Speed:** Achieves 120+ tok/s in under 3 GiB.\n- **True Plasticity:** Zero-KV cartridges remember your house rules across reboots.\nIn conclusion, this pivotal breakthrough redefines the landscape of local AI.'
DESLOP_OUT="$(echo "$SLOP_IN" | "$BIN" deslop --model "$MODEL" --loops 2 2>/dev/null)"
DESLOP_SPEC="$(echo "$SLOP_IN" | "$BIN" deslop --model "$MODEL" --loops 2 --spec-lookup 2>/dev/null)"
echo "$DESLOP_OUT"
assert_eq "deslop spec-lookup == scalar" "$DESLOP_SPEC" "$DESLOP_OUT"
if [[ -z "$DESLOP_OUT" ]] || grep -qiE "game-changer|testament to|smoking gun" <<<"$DESLOP_OUT"; then
  echo "FAIL [deslop]: output empty or retained banned slop phrases" >&2
  exit 1
fi
echo "ALL E2E ASSERTIONS PASSED!"
