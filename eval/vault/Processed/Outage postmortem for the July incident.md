---
type: Analysed
created: 2026-07-14T23:30:05+00:00
tags:
  - work
source: '[[raw_voice_20260714_232910_single.md]]'
---

## Summary
The platform was down for **2 hours 10 minutes** after the primary database failed and the **database failover** did not work. The problem was spotted by a person before any alert fired. The root weakness is that the failover had never been tested under real load.

## Action Points
- [ ] Schedule regular, real failover drills
- [ ] Add alerts based on what customers experience
- [ ] Write a step-by-step runbook for manual failover
- [ ] Write up the incident and call the most affected customers
