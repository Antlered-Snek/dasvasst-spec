# Source: <filename_or_clipboard>
- **Detected Language:** <lang>
- **Audit Status:** <PASS | FIXED_OMISSIONS>

## 1. CRITICAL Constraints (Safety, Absolute Maximums, Hard Limits)
- **[Electrical / Power | Critical]** Max supply voltage is 5.5 V — exceeding 6.0 V risks permanent IC damage.
- **[Exceptions / Gotchas | Critical]** Continuous current drops by 20% above 60 °C — derate load in enclosed spaces.

## 2. HIGH Importance (Operating Ranges, Interfaces, Timing)
- **[Interface / Timing | High]** SPI clock capped at 10 MHz — higher speeds caused packet loss in spec notes.

## 3. MEDIUM / Reference Notes (Defaults, Packaging, General Behavior)
- **[Thermal / Mechanical | Medium]** Default internal pull-up is ~40 kΩ — use external resistors on noisy lines.

## Audit Notes
- Verified against source text; added derating footnote missed in initial pass.