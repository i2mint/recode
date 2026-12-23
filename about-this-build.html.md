# About this build

This documentation was built on **2026-12-23 13:44 UTC** from commit 2457ad8 on branch master, for **recode 0.1.46** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 2457ad8cfcbcad6edaf877672a870d0766bd62ab |
| Branch              | master                                   |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/i2mint/recode         |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | i2mint/recode                                                                 |
| Run          | 51346879645                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | 2457ad8cfcbcad6edaf877672a870d0766bd62ab (in the history of the built commit) |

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

Latest release: 0.1.46, the same as the documented version.

## Reproduce

```bash
git clone https://github.com/i2mint/recode && cd recode
git checkout 2457ad8cfcbcad6edaf877672a870d0766bd62ab
pip install "epythet==0.2.26"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
