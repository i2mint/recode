# About this build

This documentation was built on **2026-12-24 03:21 UTC** from commit c6987d0 on branch master, for **recode 0.1.47** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.1.47) is behind the latest release on PyPI (0.1.48): `pip install recode` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | c6987d00bc77870308a93337b6d82f345b741f58 |
| Branch              | master                                   |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/i2mint/recode         |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | i2mint/recode                                                                 |
| Run          | 51499486028                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | c6987d00bc77870308a93337b6d82f345b741f58 (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.32  |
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

Latest release: 0.1.48, newer than the documented version (0.1.47).

## Reproduce

```bash
git clone https://github.com/i2mint/recode && cd recode
git checkout c6987d00bc77870308a93337b6d82f345b741f58
pip install "epythet==0.2.32"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
