# About this build

This documentation was built on **2026-12-24 03:28 UTC** from commit cae8de9 on branch master, for **recode 0.1.48** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | cae8de9a2cf0eb82812fb6d0f52e7b0550530baf |
| Branch              | master                                   |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/i2mint/recode         |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | i2mint/recode                                                                 |
| Run          | 51500528927                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | cae8de9a2cf0eb82812fb6d0f52e7b0550530baf (in the history of the built commit) |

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

Latest release: 0.1.48, the same as the documented version.

## Reproduce

```bash
git clone https://github.com/i2mint/recode && cd recode
git checkout cae8de9a2cf0eb82812fb6d0f52e7b0550530baf
pip install "epythet==0.2.32"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
