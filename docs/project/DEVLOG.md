# DIST.org development log

[Roadmap](ROADMAP.md) · [Limits](TODO.md) · [Changes](../../CHANGELOG.md)

## 31 December 2026 · First repository release

[Repeat the example](https://dist.org/local-power/#grid) in a new browser tab.

1. Open the four-town grid and leave each plant at **12 MW**.
2. Take the north plant offline. Three plants still cover **36 MW** of demand, with nothing to spare.
3. Lower availability to **11 MW** per plant. The towns now need another **3 MW**.

### Result

With the north plant offline, reducing each remaining plant from 12 MW to 11 MW changed the balance from zero to a 3 MW shortfall. With no freight energy saved, the factory example showed 6,000 MWh of extra energy over 20 years.

### How we checked

We ran the example in Chromium at 1440 × 900 and 390 × 836 pixels. The checks used desktop and phone-sized viewports on the same machine. We compared the source with the deployed files and verified all 88 entries in the complete ZIP using [SHA-256](../releases/v1.0.0.sha256).

The power model assumes free transfer between towns at one instant. It omits line losses, transport constraints and storage duration. The factory numbers are hypothetical. Local Power describes a proposal.
