# About this build

This documentation was built on **2026-12-29 19:19 UTC** from commit 12723e8 on branch master, for **recode 0.1.50** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.1.50) is behind the latest release on PyPI (0.1.51): `pip install recode` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 12723e83586ce2a9815fd853647079ff6a0066c8 |
| Branch              | master                                   |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/i2mint/recode         |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | i2mint/recode                                                                 |
| Run          | 52594817864                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | 12723e83586ce2a9815fd853647079ff6a0066c8 (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.36  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                           |
|---------------|---------------------------|
| theme         | auto (Sphinx theme furo)  |
| accent        | #58489b                   |
| api_generator | autosummary               |
| ignore        | tests/, scrap/, examples/ |
| agent_outputs | true                      |
| aggregates    | md                        |
| ai_artifacts  | true                      |

## Package on PyPI

Latest release: 0.1.51, newer than the documented version (0.1.50).

## Reproduce

```bash
git clone https://github.com/i2mint/recode && cd recode
git checkout 12723e83586ce2a9815fd853647079ff6a0066c8
pip install "epythet==0.2.36"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
