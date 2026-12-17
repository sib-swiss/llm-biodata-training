# Worksheet

The 4 questions of the practical, and your answers. The steps are explained in [`README.md`](README.md).

Model used:

Date:

## Questions

Copy each question from its grey box, and paste it in OpenCode.

> [!WARNING]
>
> In the step **Without tools** only, put this line in front of each question, so the agent behaves like a regular chat assistant:
>
> ```
> Answer using only your own knowledge and web search or fetch. Do not run shell commands or scripts.
> ```

### Question 1

```
The human genes in @genes.txt came out of a differential expression experiment.

Do the proteins they encode interact with each other more than expected by chance? Give the number of interactions observed and expected, and the p-value.

Which KEGG pathway is the most enriched, with which FDR, and how many genes of the list are in it?
```

<details>
<summary>Hint: which resource</summary>

[STRING](https://string-db.org): protein-protein interactions and functional enrichment

</details>

### Question 2

```
According to the Open Targets Platform, which 5 targets have the highest overall association score with hidradenitis suppurativa?

Give the score of each, and the type of evidence that drives it.
```

<details>
<summary>Hint: which resource</summary>

[Open Targets Platform](https://platform.opentargets.org): target-disease associations

</details>

### Question 3

```
Which reactions in Rhea involve melatonin, and which reviewed human proteins in UniProt are annotated as catalyzing them?

Give the Rhea identifiers, the equations, and the UniProt accessions.
```

<details>
<summary>Hint: which resource</summary>

[Expasy](https://www.expasy.org): SIB resources, among which UniProt and Rhea, queried with SPARQL

</details>

### Question 4

```
How frequent is the variant rs113851554 in gnomAD v4?

Give the overall allele frequency, the number of homozygous individuals, and the genetic ancestry groups with the highest and the lowest frequency.
```

<details>
<summary>Hint: which resource</summary>

[gnomAD](https://gnomad.broadinstitute.org): no official MCP server, look for a skill

</details>

## Without tools

Ask each question with the line of the warning in front.

| # | Answer (key values) | Sure or guessing? | Checked on the resource website? |
| --- | --- | --- | --- |
| 1 | | | |
| 2 | | | |
| 3 | | | |
| 4 | | | |

## Tools found

| # | Resource | MCP server or skill | Where did you find it | Who runs it |
| --- | --- | --- | --- | --- |
| 1 | | | | |
| 2 | | | | |
| 3 | | | | |
| 4 | | | | |

## With tools

Ask the same questions again, without the line of the warning above.

| # | Answer (key values) | Tools called | Number of calls | What changed |
| --- | --- | --- | --- | --- |
| 1 | | | | |
| 2 | | | | |
| 3 | | | | |
| 4 | | | | |
