---
name: A faster engine or a faster published result
about: Qwen4-35B-A3B measured faster than the numbers in the README on a Radeon RX 7000 card
title: "Faster: <engine> on <card>"
labels: comparison
---

The README states what was measured on one card with one model file. If you have a faster number, we add it to `docs/BENCHMARKS.md` (section 7) and measure it on our card where we can.

- Card (name and PCI id), driver, operating system:
- Engine and version (a commit id if possible):
- Model file and its checksum (SHA-256):
- Prompt, or a link to it:
- Exact command line and settings (context size, drafting mode, sampling):
- Speed with its unit (tokens per second of decoding, or of prompt reading), and how it was timed (client side or server side, how many tokens, how many rounds):
- A link to the published source, if it is published:
