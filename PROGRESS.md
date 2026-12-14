# Progress (12 Dec 2026)
Done: engine180/, backend (/api/health, /api/simulate), Single design screen (plain HTML).
Tested (Linux, system ngspice): passing preset 59.13 dB, 50.47 MHz, 62.20 deg, 0.775 mW; failing start 62.23 dB, 13.97 MHz, 50.12 deg, 0.187 mW; tt sweep 5/9. All match.
Not tested: browser page, HTTP server, Windows, SKY130 fallback.
Next: PVT and Optimiser tabs, Show backend drawer, PowerShell switch, streaming/queue/cancel, OTA diagram, /, /story, /benchmarks, React stack, self-hosted fonts, images.
Model: PTM 180 nm (CC BY 4.0), SJTU-YONGFU-RESEARCH-GRP/spice_model_collections.
Run: copy .env.example .env; set NGSPICE_BIN; powershell -ExecutionPolicy Bypass -File .\start.ps1
