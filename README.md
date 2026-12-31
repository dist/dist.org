<p align="center">
  <a href="https://dist.org/"><img src="docs/media/cover.jpg" width="1000" alt="DIST.org · Local Power and the microreactor timeline on two phones"></a>
</p>

<p align="center">
  <strong>Could three power plants keep four towns running?</strong><br>
  Explore a proposal for local generation, try the numbers and see what families can build together.
</p>

<p align="center">
  <a href="https://dist.org/"><img alt="Visit dist.org" src="https://img.shields.io/badge/visit-dist.org-9463d7?style=flat-square"></a>
  <a href="https://github.com/dist/dist.org/releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/release/dist/dist.org?style=flat-square&amp;color=9463d7"></a>
  <a href="https://github.com/dist/dist.org/actions/workflows/site.yml"><img alt="Website checks" src="https://github.com/dist/dist.org/actions/workflows/site.yml/badge.svg?branch=main"></a>
  <a href="https://github.com/dist/dist.org/releases/tag/v1.1.0"><img alt="17 pages" src="https://img.shields.io/badge/pages-17-44506a?style=flat-square"></a>
</p>

<p align="center">
  <strong><a href="https://dist.org/local-power/#grid">Try the grid</a></strong> &nbsp; · &nbsp;
  <a href="https://dist.org/local-power/#microreactors">Nuclear timeline</a> &nbsp; · &nbsp;
  <a href="#quick-start">Quick start</a> &nbsp; · &nbsp;
  <a href="https://github.com/dist/dist.org/releases">Releases</a> &nbsp; · &nbsp;
  <a href="CHANGELOG.md">Changelog</a> &nbsp; · &nbsp;
  <a href="docs/project/ROADMAP.md">Roadmap</a> &nbsp; · &nbsp;
  <a href="https://github.com/dist/dist.org/issues/new/choose">Feedback</a>
</p>

---

## What it is

Start with a town that needs 9 MW. Give it a plant that can supply 12 MW. Now connect it to three neighbors built the same way. Those four extra margins can cover an entire town.

DIST plans to launch its first community microreactor project in **2028–2029** and aims to deliver electricity in **2031–2036**. [Explore the targets and research](https://dist.org/local-power/#microreactors) to see what would have to happen along the way.

## Quick start

[**Try the grid →**](https://dist.org/local-power/#grid)

1. Open the four-town grid and leave each plant at **12 MW**.
2. Take the north plant offline. Three plants still cover **36 MW** of demand, with nothing to spare.
3. Lower availability to **11 MW** per plant. The towns now need another **3 MW**.

## Screenshots

<p align="center">
  <a href="https://dist.org/local-power/"><img src="docs/media/screen-1.jpg" width="31%" alt="Local Power"></a>
  <a href="https://dist.org/local-power/#grid"><img src="docs/media/screen-2.jpg" width="31%" alt="One plant offline"></a>
  <a href="https://dist.org/vietnam/"><img src="docs/media/screen-3.jpg" width="31%" alt="Violet’s Wing"></a>
</p>

## Explore the website

| Open | What to try |
| --- | --- |
| [Microreactors](https://dist.org/local-power/#research) | Compare three designs and see how fuel and construction costs affected four scenarios for Nome, Alaska. |
| [Factories](https://dist.org/local-power/#balance) | Change construction, operating and freight energy to test a 20-year tradeoff. |
| [Clean living](https://dist.org/local-power/#rules) | Consider how a town could limit pollution and still welcome a second factory. |
| [Freedom](https://dist.org/local-power/#freedom) | Explore private enterprise, basic services and shared returns from automation. |
| [Community library](https://dist.org/library/#community) | Find the academy, gym and animal programs. |
| [DIST Labs](https://dist.org/labs/#models) | Run three small AI examples in the browser. |
| [The Understanding](https://dist.org/understanding/) | Explore six linked stories, experiments and a short film. |
| [Violet’s Wing](https://dist.org/vietnam/) | Follow a bilingual illustrated story through Vietnam. |

## Run locally

[**Download the complete website**](https://github.com/dist/dist.org/releases/download/v1.1.0/dist.org-v1.1.0.zip) (42.9 MB) · [SHA-256](https://github.com/dist/dist.org/releases/download/v1.1.0/SHA256SUMS.txt) · [Release notes](https://github.com/dist/dist.org/releases/tag/v1.1.0)

Unzip the archive and run this command in the folder containing `public/`. All three sites use the same directory layout.

```sh
python -m http.server 8000 --bind 127.0.0.1 --directory public
```

Open [localhost:8000](http://127.0.0.1:8000/). The site uses root-relative paths, so opening the HTML files directly can break navigation. External links and services still need an internet connection.

## Development

Start in [Local Power](public/local-power/). Its HTML, CSS and JavaScript are self-contained apart from the common fonts, navigation and footer styles in [assets](public/assets/). The [library](public/library/) links the activities.

Run `python tools/check.py` in a source checkout with Python 3.9 or newer. It checks page titles, project links and referenced website sections. Run `python tools/check.py --release v1.1.0` on the full release tree to verify all 120 files.

| Project records | What you’ll find |
| --- | --- |
| [Roadmap](docs/project/ROADMAP.md) | Questions to investigate next |
| [Development log](docs/project/DEVLOG.md) | Steps, observations and scope of each check |
| [Known limits](docs/project/TODO.md) | Where the current example stops |
| [Contributing](CONTRIBUTING.md) | How to report a result or propose a change |
| [Release feed](https://github.com/dist/dist.org/releases.atom) | Versioned website downloads and notes |

## Questions and feedback

[Share an observation](https://github.com/dist/dist.org/issues/new?template=01-observation.yml) · [Report a problem](https://github.com/dist/dist.org/issues/new?template=02-bug.yml) · [Propose an experiment](https://github.com/dist/dist.org/issues/new?template=03-study.yml)

Existing license and credit notices stay with the files they cover. This release grants no additional license for the code, branding or media.

---

**DIST CORP** &nbsp; · &nbsp; [dist.us](https://github.com/dist/dist.us) · [dist.net](https://github.com/dist/dist.net) · [Development tracker](https://github.com/dist/development)
