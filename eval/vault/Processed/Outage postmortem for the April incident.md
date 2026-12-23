---
type: Analysed
created: 2026-04-22T23:05:24+00:00
tags:
  - work
source: '[[raw_voice_20260422_230338_single.md]]'
---

## Summary
The whole platform was down for **47 minutes** because of an **expired certificate**. It was a preventable failure rather than an attack or a software bug, and the postmortem should stay blameless. The fixes focus on removing the reliance on people remembering dates.

## Action Points
- [ ] Set up automatic certificate renewal
- [ ] Make a list of all certificates and their expiry dates
- [ ] Have expiry warnings page a person directly
- [ ] Write the postmortem and send a plain-language note to customers
