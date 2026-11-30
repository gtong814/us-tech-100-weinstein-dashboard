# US Tech 100 (Nasdaq-100) Stan Weinstein 4-Stage Dashboard

Automated quantitative scanner and static GitHub Pages dashboard tracking all Nasdaq-100 constituents using Stan Weinstein's 4-Stage framework, 50D/200D bias guardrails, Relative Strength vs. `^NDX`, 20D Volume Ratio, and 20D Chaikin Money Flow (CMF).

## Live Dashboard
`https://<your-github-username>.github.io/us-tech-100-weinstein-dashboard/`

## Features
- **Automated Daily Updates**: Runs Mon–Fri at 22:30 UTC (06:30 HKT Tue–Sat) via GitHub Actions.
- **Stage 2A Risk Discipline**: Enforces price > 200D SMA, 200D slope ≥ -1.0%, 50D bias golden zone (+2% to +8%, hard ban > +12%), and 1.5x–3.5x healthy breakout volume.
- **Interactive Web UI**: Stage filter tabs, live ticker/company/sector search, sortable numeric columns, and one-click `.xlsx` export.
