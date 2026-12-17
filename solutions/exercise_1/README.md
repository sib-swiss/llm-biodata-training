# Solution of exercise 1

One working solution of [`exercise_1/`](../../exercise_1): the tools we chose for each question, why, and the answers to expect with and without them.

If you follow the course on your own, do the exercise first, and come here to compare. There is more than one good solution: another server or skill that gives the same values is as valid as the ones below.

## Apply the solution

[`opencode.jsonc`](opencode.jsonc) is the config of the solution, with the 3 MCP servers used for questions 1 to 3, and the path of the skills for question 4.

1. Download the skills, as in step 4 of the exercise: from the top folder of the file browser, `Git` > `Clone a Repository`, and paste `https://github.com/google-deepmind/science-skills.git`. The folder `science-skills` must be next to `llm-biodata-training`.
2. Copy the content of [`opencode.jsonc`](opencode.jsonc) in `exercise_1/opencode.jsonc`
3. Restart OpenCode from `exercise_1`, and check with `/mcp` that the 3 servers are connected, and with `/skills` that `gnomad-database` is listed

## Tools

How we got there, following step 2 of the exercise:

1. Each question names its resource, or the hint does. The first place to look is the website of that resource, or its GitHub organisation: STRING, Open Targets and Expasy each run an official MCP server.
2. The same 3 servers are in the [dbcls list](https://github.com/dbcls/remote-mcp-servers) of remote servers, which confirms the URL and that they are still working.
3. gnomAD has no official MCP server. Searching "gnomad" on [skills.sh](https://www.skills.sh) leads to the science-skills repository of Google DeepMind, which has one skill per database.

| # | Resource | Tool | Run by | Found in |
| --- | --- | --- | --- | --- |
| 1 | STRING | MCP server `https://mcp.string-db.org/` | STRING consortium | [dbcls list](https://github.com/dbcls/remote-mcp-servers), [string-db.org](https://string-db.org) |
| 2 | Open Targets Platform | MCP server `https://mcp.platform.opentargets.org/mcp` | Open Targets | [dbcls list](https://github.com/dbcls/remote-mcp-servers), [github.com/opentargets/platform-mcp](https://github.com/opentargets/platform-mcp) |
| 3 | UniProt and Rhea | MCP server `https://chat.expasy.org/mcp/` | SIB | [dbcls list](https://github.com/dbcls/remote-mcp-servers), [expasy.org](https://www.expasy.org) |
| 4 | gnomAD | Skill `gnomad-database` | Google DeepMind | [science-skills](https://github.com/google-deepmind/science-skills), [skills.sh](https://www.skills.sh) |

The 3 MCP servers are remote, public, without authentication, and run by the provider of the resource: the first choice in the order of preference of the exercise, with nothing to install and nobody else to trust than the database itself. The skill is community content: it runs Python scripts with `uv`, calling the public API of gnomAD, and its code is short enough to be read before use.

## Expected answers

Obtained on 2026-12-11 by calling the tools directly. These are live databases, updated several times a year: your values can differ a little. Each section gives where to check on the website of the resource.

The "without tools" column is what an assistant with web search only answered on the same day (Claude, up to 3 web searches per question). Your model will answer differently, the pattern is usually the same: the biology is often right, the values asked for are missing, guessed, or taken from another source than the one asked.

### 1. Enrichment of a gene list · STRING

Tools called: `string_ppi_enrichment` for the interactions observed and expected, `string_enrichment` for the pathways, both with the gene list and the species (9606 for human).

| | With the MCP server | Without tools |
| --- | --- | --- |
| Interactions | 105 observed, 5 expected, 23 proteins | "about 90 to 110 observed, 5 to 10 expected", given as a guess |
| PPI enrichment p-value | 1e-64 | "< 1e-16", guess |
| Top KEGG pathway | hsa04141 Protein processing in endoplasmic reticulum | Same pathway, deduced from the gene names |
| Genes in the pathway, FDR | 11 genes, FDR 4.03e-15 | 11 genes, FDR "1e-14 to 1e-17", guess |

The 11 genes: ATF4, DDIT3, DNAJC3, EDEM1, HERPUD1, HSPA5, HYOU1, PDIA4, SEL1L, SYVN1, XBP1. The list is 18 genes of the unfolded protein response, and 5 unrelated genes (GJB2, KRT20, MYH7, OR51E2, TTR).

The LLM recognises the theme from the gene names. It cannot run the statistics: with a list from a real experiment, without an obvious theme, there is nothing to recognise.

Check on [string-db.org](https://string-db.org): `Multiple proteins`, paste the list, then the `Analysis` tab.

### 2. Target-disease associations · Open Targets

Tools called: `search_entities` to get the disease identifier (MONDO_0006559), `get_open_targets_graphql_schema` to learn how to write the query, `query_open_targets_graphql` to run it.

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

Tools called: `search_sparql_examples` to find queries close to the question, sometimes `search_sparql_classes`, then `execute_sparql_query`. The agent writes the SPARQL query itself, from the examples. Melatonin is CHEBI:16796.

<details>
<summary>Queries giving the table below</summary>

Reactions involving melatonin, on `https://sparql.rhea-db.org/sparql/`:

```sparql
PREFIX CHEBI: <http://purl.obolibrary.org/obo/CHEBI_>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX rh: <http://rdf.rhea-db.org/>
SELECT DISTINCT ?accession ?equation WHERE {
  ?reaction rdfs:subClassOf rh:Reaction ; rh:accession ?accession ; rh:equation ?equation ;
    rh:side/rh:contains/rh:compound/rh:chebi CHEBI:16796 .
} ORDER BY ?accession
```

Reviewed human proteins catalyzing them, on `https://sparql.uniprot.org/sparql/`, with a federated query to Rhea:

```sparql
PREFIX CHEBI: <http://purl.obolibrary.org/obo/CHEBI_>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX rh: <http://rdf.rhea-db.org/>
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
PREFIX taxon: <http://purl.uniprot.org/taxonomy/>
PREFIX up: <http://purl.uniprot.org/core/>
SELECT DISTINCT ?protein ?gene ?reaction ?equation WHERE {
  SERVICE <https://sparql.rhea-db.org/sparql> {
    ?reaction rdfs:subClassOf rh:Reaction ; rh:equation ?equation ;
      rh:side/rh:contains/rh:compound/rh:chebi CHEBI:16796 .
  }
  ?protein up:organism taxon:9606 ; up:reviewed true ;
    up:annotation/up:catalyticActivity/up:catalyzedReaction ?reaction ;
    up:encodedBy/skos:prefLabel ?gene .
} ORDER BY ?gene
```

</details>

| Reaction | Equation | Human protein |
| --- | --- | --- |
| RHEA:15573 | N-acetylserotonin + S-adenosyl-L-methionine = melatonin + S-adenosyl-L-homocysteine + H(+) | ASMT (P46597) |
| RHEA:62512 | melatonin + 2-oxoglutarate + O2 = 2-hydroxymelatonin + succinate + CO2 | None |
| RHEA:66144 | 5-methoxytryptamine + acetyl-CoA = melatonin + CoA + H(+) | None |
| RHEA:67208 | melatonin + H2O = 5-methoxytryptamine + acetate | AADAC (P22760) |

Without tools: RHEA:15573 and ASMT only, with the right identifier. Two other reactions mentioned from memory without identifier, one of them attributed to human AANAT. AADAC missing. CYP1A1, CYP1A2, CYP1B1 and CYP2C19 added from the literature, with a note that their annotation could not be checked: no reviewed human protein other than ASMT and AADAC is annotated with a Rhea reaction involving melatonin.

The question is about what the databases contain, not about what is known of melatonin metabolism. Only a query on the databases answers it.

Check on [rhea-db.org](https://www.rhea-db.org) by searching `melatonin`, and on the UniProt entries [P46597](https://www.uniprot.org/uniprotkb/P46597) and [P22760](https://www.uniprot.org/uniprotkb/P22760).

### 4. Allele frequencies · gnomAD skill

The agent loads the skill `gnomad-database`, then runs its script:

```sh
uv run ../../science-skills/skills/gnomad_database/scripts/get_variant_frequency.py --rsid rs113851554 --output variant_frequency.json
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

Not tested for this practical. If you found one of them, compare its answers with the tables above.

| # | Alternative |
| --- | --- |
| 1 | Skill `string-database` of science-skills |
| 2 | Skill `opentargets-database` of science-skills. The community [BioContextAI knowledgebase](https://biocontext.ai) MCP server also has a `query_open_targets_graphql` tool. |
| 3 | [TogoMCP](https://togomcp.rdfportal.org/mcp) (`run_sparql`, `search_rhea_entity`), skill `uniprot-database` of science-skills |

## Good to know

- With 3 servers enabled the agent gets 41 tool descriptions in every request. Small models pick better with 1 server enabled at a time: set `"enabled": false` on the others.
- In step 1 some agents ignore the instruction and call the API of the resource from the shell. This is what a skill does: the same calls, written down once and reviewed.
- Outside of the course JupyterLab, you need OpenCode 1.x (the config was written for 1.18), `git`, and `uv` to run the scripts of the skill.
