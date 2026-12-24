# About this build

This documentation was built on **2026-12-24 03:37 UTC** from commit 5bb66e3 on branch master, for **recode 0.1.49** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 5bb66e309d48e44a3a4182cb2853317c4401519e |
| Branch              | master                                   |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/i2mint/recode         |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | i2mint/recode                                                                 |
| Run          | 51501842416                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | 5bb66e309d48e44a3a4182cb2853317c4401519e (in the history of the built commit) |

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

Latest release: 0.1.49, the same as the documented version.

## Reproduce

```bash
git clone https://github.com/i2mint/recode && cd recode
git checkout 5bb66e309d48e44a3a4182cb2853317c4401519e
pip install "epythet==0.2.32"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
