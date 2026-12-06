# Source: <filename_or_clipboard>
- **Detected Language:** <lang>
- **Audit Status:** <PASS | FIXED_OMISSIONS | AUDIT_INCOMPLETE>

> Cite every extracted fact at the end of its bullet. For PDFs, use `(p. N)` with
> the original page number. For other sources without pages, use `(source: filename)`.
> Never invent a value, page number, or citation.

## 1. CRITICAL Constraints (Safety, Absolute Maximums, Hard Limits)
- **[Electrical / Power | Critical]** Max supply voltage is 5.5 V — exceeding 6.0 V risks permanent IC damage. (p. 4)
- **[Exceptions / Gotchas | Critical]** Continuous current drops by 20% above 60 °C — derate load in enclosed spaces. (p. 7)

## 2. HIGH Importance (Operating Ranges, Interfaces, Timing)
- **[Interface / Timing | High]** SPI clock capped at 10 MHz — higher speeds caused packet loss in spec notes. (p. 11)

## 3. MEDIUM / Reference Notes (Defaults, Packaging, General Behavior)
- **[Thermal / Mechanical | Medium]** Default internal pull-up is ~40 kΩ — use external resistors on noisy lines. (p. 13)

## Audit Notes
- Verified against source text; added derating footnote missed in initial pass.