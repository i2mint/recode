# About this build

This documentation was built on **2026-12-22 06:05 UTC** from commit eb54ed6 on branch master, for **recode 0.1.43** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.1.43) is behind the latest release on PyPI (0.1.44): `pip install recode` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | eb54ed6cc1f81dfac0e67e2b7969f503c30a6756 |
| Branch              | master                                   |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/i2mint/recode         |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | i2mint/recode                                                                 |
| Run          | 50986609547                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | eb54ed6cc1f81dfac0e67e2b7969f503c30a6756 (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.26  |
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

Latest release: 0.1.44, newer than the documented version (0.1.43).

## Reproduce

```bash
git clone https://github.com/i2mint/recode && cd recode
git checkout eb54ed6cc1f81dfac0e67e2b7969f503c30a6756
pip install "epythet==0.2.26"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
