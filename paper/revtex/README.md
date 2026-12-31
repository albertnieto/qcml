# arXiv paper template (REVTeX 4.2, APS two-column)

A plain APS PRX two-column REVTeX scaffold with a Supplemental Material section, built to
the source structure of [arXiv:2611.03329](https://arxiv.org/abs/2611.03329). Authors,
emails and affiliations are placeholders.

## Files

| File | Role |
|------|------|
| `main.tex` | Article: front matter, body, acknowledgments, data and code availability, references, then Supplemental Material |
| `supplemental_material_input.tex` | Supplemental Material (SM): one column, S1, S2, … |
| `generated_numbers.tex` | Derived numbers as macros (script-generated; do not edit by hand) |
| `scripts/generate_numbers.py` | Example generator (Wilson interval) |
| `references.bib` | Bibliography (REVTeX default `apsrev4-2`) |
| `00README.json` | Tells arXiv to compile with pdflatex |

## Placeholders to replace

- Author names, `\email`, and `\affiliation`
- Title, abstract, keywords, `\hypersetup`
- Body sections and the example table
- The competing-interests sentence if your situation differs
- `references.bib` entries

Optional equal-contribution note: the same `\thanks{These authors contributed equally to this work.}` on each co-first author (the `\doauthor` patch in the preamble keeps shared notes from printing twice).

## Start a paper version

```bash
cp -r paper/revtex paper/<name>-arxiv   # a copy per paper; keep this folder as the template
cd paper/<name>-arxiv
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

Needs `revtex4-2`, `cleveref`, `mathtools`, `microtype`.

## arXiv upload

Upload `main.tex`, `supplemental_material_input.tex`, `generated_numbers.tex`, `main.bbl`,
`references.bib`, `00README.json`, figures, and analysis scripts under `anc/`. Exclude
`mainNotes.bib` and other build files.
