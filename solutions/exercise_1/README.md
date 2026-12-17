# Solution of exercise 1

For trainers. The exercise is in [`exercise_1/`](../../exercise_1).

| File | Content |
| --- | --- |
| [`opencode.jsonc`](opencode.jsonc) | Config with the 3 MCP servers used for questions 1 to 3, and the path of the skills for question 4 |
| [`install-skills.sh`](install-skills.sh) | Fallback: installs the skill used for question 4 in `exercise_1/.opencode/skills/` |
| [`check.py`](check.py) | Checks that the MCP servers answer, and prints the current answers to the 4 questions |

To apply the solution:

1. In OpenCode started from `exercise_1`, ask the agent: `Clone the repository https://github.com/google-deepmind/science-skills in the current directory`
2. Copy the content of [`opencode.jsonc`](opencode.jsonc) in `exercise_1/opencode.jsonc`
3. Restart OpenCode from `exercise_1`, and check with `/mcp` and `/skills`

If the skill `gnomad-database` is not listed by `/skills`, copy it in `exercise_1/.opencode/skills/` instead, from a terminal at the root of the repository:

```sh
./solutions/exercise_1/install-skills.sh
```

## Tools

| # | Resource | Tool | Run by | Found in |
| --- | --- | --- | --- | --- |
| 1 | STRING | MCP server `https://mcp.string-db.org/` | STRING consortium | [dbcls list](https://github.com/dbcls/remote-mcp-servers), [string-db.org](https://string-db.org) |
| 2 | Open Targets Platform | MCP server `https://mcp.platform.opentargets.org/mcp` | Open Targets | [dbcls list](https://github.com/dbcls/remote-mcp-servers), [github.com/opentargets/platform-mcp](https://github.com/opentargets/platform-mcp) |
| 3 | UniProt and Rhea | MCP server `https://chat.expasy.org/mcp/` | SIB | [dbcls list](https://github.com/dbcls/remote-mcp-servers), [expasy.org](https://www.expasy.org) |
| 4 | gnomAD | Skill `gnomad-database` | Google DeepMind | [science-skills](https://github.com/google-deepmind/science-skills), [skills.sh](https://www.skills.sh) |

The 3 MCP servers are remote, public, without authentication, and run by the provider of the resource. The skill runs Python scripts with `uv`, calling the public API of gnomAD.

## Expected answers

Obtained on 2026-12-11 by calling the tools directly. These are live databases: run `check.py` to get the current values before comparing.

```sh
uv run solutions/exercise_1/check.py
```

The "without tools" column is what an assistant with web search only answered on the same day (Claude, up to 3 web searches per question). Your model will answer differently, the pattern is usually the same: the biology is often right, the values asked for are missing, guessed, or taken from another source than the one asked.

### 1. Enrichment of a gene list · STRING

Tools called: `string_ppi_enrichment`, `string_enrichment` (species 9606).

| | With the MCP server | Without tools |
| --- | --- | --- |
| Interactions | 105 observed, 5 expected, 23 proteins | "about 90 to 110 observed, 5 to 10 expected", given as a guess |
| PPI enrichment p-value | 1e-64 | "< 1e-16", guess |
| Top KEGG pathway | hsa04141 Protein processing in endoplasmic reticulum | Same pathway, deduced from the gene names |
| Genes in the pathway, FDR | 11 genes, FDR 4.03e-15 | 11 genes, FDR "1e-14 to 1e-17", guess |

The 11 genes: ATF4, DDIT3, DNAJC3, EDEM1, HERPUD1, HSPA5, HYOU1, PDIA4, SEL1L, SYVN1, XBP1. The list is 18 genes of the unfolded protein response, and 5 unrelated genes (GJB2, KRT20, MYH7, OR51E2, TTR).

The LLM recognises the theme from the gene names. It cannot run the statistics: with a list from a real experiment, without an obvious theme, there is nothing to recognise.

### 2. Target-disease associations · Open Targets

Tools called: `search_entities` to get the disease identifier (MONDO_0006559), `get_open_targets_graphql_schema`, `query_open_targets_graphql`.

With the MCP server, Open Targets release 26.12:

| Target | Overall score | Main evidence |
| --- | --- | --- |
| PSEN1 | 0.741 | Genetics |
| NCSTN | 0.735 | Genetics and literature |
| PSENEN | 0.658 | Genetics (literature-curated) |
| TNF | 0.612 | Clinical, literature |
| IL17A | 0.600 | Clinical, literature |

Without tools: the same 5 targets, deduced from what is known of the disease, in another order (NCSTN first) and with invented scores. No page of the platform is indexed by search engines.

The ranking depends on the release: in 26.09 the fifth target was KLF5, and IL17A was sixth. Check on the [platform](https://platform.opentargets.org/disease/MONDO_0006559/associations).

### 3. Reactions and enzymes · Expasy

Tools called: `search_sparql_examples`, sometimes `search_sparql_classes`, then `execute_sparql_query` on `https://sparql.uniprot.org/sparql/`, with a federated query to Rhea. Melatonin is CHEBI:16796. The queries are in [`check.py`](check.py).

| Reaction | Equation | Human protein |
| --- | --- | --- |
| RHEA:15573 | N-acetylserotonin + S-adenosyl-L-methionine = melatonin + S-adenosyl-L-homocysteine + H(+) | ASMT (P46597) |
| RHEA:62512 | melatonin + 2-oxoglutarate + O2 = 2-hydroxymelatonin + succinate + CO2 | None |
| RHEA:66144 | 5-methoxytryptamine + acetyl-CoA = melatonin + CoA + H(+) | None |
| RHEA:67208 | melatonin + H2O = 5-methoxytryptamine + acetate | AADAC (P22760) |

Without tools: RHEA:15573 and ASMT only, with the right identifier. Two other reactions mentioned from memory without identifier, one of them attributed to human AANAT. AADAC missing. CYP1A1, CYP1A2, CYP1B1 and CYP2C19 added from the literature, with a note that their annotation could not be checked: no reviewed human protein other than ASMT and AADAC is annotated with a Rhea reaction involving melatonin.

The question is about what the databases contain, not about what is known of melatonin metabolism. Only a query on the databases answers it.

### 4. Allele frequencies · gnomAD skill

The agent loads the skill `gnomad-database`, then runs its script:

```sh
uv run science-skills/skills/gnomad_database/scripts/get_variant_frequency.py --rsid rs113851554 --output variant_frequency.json
```

With the skill, gnomAD v4 (`gnomad_r4`), variant 2-66523432-G-T:

| | Value |
| --- | --- |
| Allele frequency | 0.0416 (6328 / 152298 alleles) |
| Homozygotes | 156 |
| Highest | Finnish 0.0836, Amish 0.0813 |
| Lowest | East Asian 0.0004, African/African American 0.0100 |

Other groups: Ashkenazi Jewish 0.0585, non-Finnish European 0.0561, Middle Eastern 0.0476, South Asian 0.0435, Admixed American 0.0408.

Without tools: no value found, gnomAD pages are not indexed. Guesses: frequency "0.04 to 0.06", "200 to 300" homozygotes, highest in Europeans, lowest in East Asians.

Things to look at in the answer:

- The variant is intronic: there is only genome data, the exome part of the result is empty
- The result also has the HGDP and 1000 Genomes samples (`hgdp:makrani`, `1kg:fin`...). These are a few dozen alleles each, an agent picking the maximum without care reports one of them (Makrani, 0.27) as the group with the highest frequency.
- On first use the skill asks the agent to tell you about the gnomAD terms of use, and to record it in `.licenses/`

Check on [gnomAD](https://gnomad.broadinstitute.org/variant/2-66523432-G-T?dataset=gnomad_r4).

## Other tools that can work

Not tested for this practical. Useful to discuss when a participant finds another way.

| # | Alternative |
| --- | --- |
| 1 | Skill `string-database` of science-skills |
| 2 | Skill `opentargets-database` of science-skills. The community [BioContextAI knowledgebase](https://biocontext.ai) MCP server also has a `query_open_targets_graphql` tool. |
| 3 | [TogoMCP](https://togomcp.rdfportal.org/mcp) (`run_sparql`, `search_rhea_entity`), skill `uniprot-database` of science-skills |

## Notes for trainers

- Run `check.py` a few days before the course. A server that moved shows as `FAIL`, an answer that changed shows in the output: update the tables above.
- `opencode.jsonc` uses the format of OpenCode 1.x, the JupyterLab image ships 1.18.33.
- `uv` and `git` must be preinstalled in the JupyterLab image, participants are not asked to install anything. The skill also needs outgoing HTTPS to `gnomad.broadinstitute.org`, and installing it needs `github.com`. The MCP servers need outgoing HTTPS to `mcp.string-db.org`, `mcp.platform.opentargets.org` and `chat.expasy.org`.
- With 3 servers enabled the agent gets 41 tool descriptions in every request. Small models pick better with 1 server enabled at a time.
- In step 1 some agents ignore the instruction and call the API of the resource from the shell. It is a good moment to discuss what a skill is: the same thing, written down once and reviewed.
