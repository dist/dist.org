# DIST.org development log

[Roadmap](ROADMAP.md) · [Limits](TODO.md) · [Changes](../../CHANGELOG.md)

## 31 December 2026 · Local nuclear power

Search the [library](https://dist.org/library/) for **Kaleidos**. Open **Nuclear timeline** and compare the [research notes](https://dist.org/local-power/#research). The project launch and first delivery are both measured from December 2026. We compared the cost bars with Table 26 in [Idaho National Laboratory’s report](https://inldigitallibrary.inl.gov/content/uploads/50/2026/04/Sort_65488.pdf). In study order, the figures are 44¢, 44¢, 45¢ and 42¢ per kWh.

### Checks and results

- Chromium at 15 widths between 320 and 1920 pixels. Checked horizontal overflow, heading spacing, unique IDs and all chapter links. The small-screen heading needed a space at its line break. We added that check and repeated the run.
- At 390 × 844 and 1440 × 900, checked the homepage link, library search, keyboard access to the criticality explanation, the grid outage and factory payback controls. The previous grid and factory results still hold.
- With JavaScript off at 375 × 820, the dates and the disclosure remained readable. These were browser viewports on one computer.
- Verified every file in the unpacked website against the [release manifest](../releases/v1.1.0.sha256).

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
