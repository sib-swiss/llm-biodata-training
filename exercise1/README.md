# Practical: find the right tool for your agent

A coding agent with an LLM and web access answers general biology questions well. It does much worse when the answer has to be **computed** from a database (an enrichment, a count, a query across two databases), or sits behind a web application that a search engine does not index (association scores, allele frequencies).

In this practical you get 4 such questions. For each one you will:

1. Ask the agent as it is, and write down what it answers
2. Search for an **MCP server** or a **skill** that gives access to the right resource
3. Add it to the agent
4. Ask again, and compare

You use [OpenCode](https://opencode.ai), already installed in your JupyterLab and configured with an LLM.

| File | Content |
| --- | --- |
| [`opencode.jsonc`](opencode.jsonc) | Project config for OpenCode, where you add the MCP servers |
| [`data/genes.txt`](data/genes.txt) | Gene list for question 1 |
| [`answers.md`](answers.md) | Worksheet to fill in |
| [`solution/`](solution) | Tools to use, config, and expected answers. Try first. |

## Setup

Open a terminal in JupyterLab (`File` > `New` > `Terminal`), and go to this folder. OpenCode reads `opencode.jsonc` and the skills from the folder it is started in, so always start it from here:

```sh
cd practical-find-tools
opencode
```

Useful in OpenCode:

| Action | How |
| --- | --- |
|Start a new conversation| `/new` |
| Pick another model | `/models` |
| Attach a file to your message |`@data/genes.txt`|
| Run a shell command | `!` at the start of the message, e.g. `!ls` |
|Quit| `ctrl+c` |

Check that no MCP server is configured yet:

```sh
opencode mcp list
```

## Questions

Questions 1 to 3 are best answered with MCP servers, question 4 with a skill. They are independent, start with the one closest to your work.

### Question 1

The human genes in `@data/genes.txt` came out of a differential expression experiment.

Do the proteins they encode interact with each other more than expected by chance? Give the number of interactions observed and expected, and the p-value.

Which KEGG pathway is the most enriched, with which FDR, and how many genes of the list are in it?

### Question 2

According to the Open Targets Platform, which 5 targets have the highest overall association score with hidradenitis suppurativa?

Give the score of each, and the type of evidence that drives it.

### Question 3

Which reactions in Rhea involve melatonin, and which reviewed human proteins in UniProt are annotated as catalyzing them?

Give the Rhea identifiers, the equations, and the UniProt accessions.

### Question 4

How frequent is the variant rs113851554 in gnomAD v4?

Give the overall allele frequency, the number of homozygous individuals, and the genetic ancestry groups with the highest and the lowest frequency.

<details>
<summary>Hints: which resource for which question</summary>

1. [STRING](https://string-db.org): protein-protein interactions and functional enrichment
2. [Open Targets Platform](https://platform.opentargets.org): target-disease associations
3. [Expasy](https://www.expasy.org): SIB resources, among which UniProt and Rhea, queried with SPARQL
4. [gnomAD](https://gnomad.broadinstitute.org): no official MCP server, look for a skill

</details>

## Step 1: ask without tools

Ask each of the [questions](#questions) in a new conversation (`/new`), with this line in front, so the agent behaves like a regular chat assistant:

```
Answer using only your own knowledge and web search or fetch. Do not run shell commands or scripts.
```

Write the answers in [`answers.md`](answers.md). For each one, note:

- Does it give the numbers and identifiers asked for, or does it stay vague?
- Does it say where each value comes from?
- If you ask the same question again in a new conversation, do you get the same identifiers and numbers?

> [!WARNING]
>
> An answer can look precise and still be invented. Identifiers (`RHEA:...`, `ENSG...`, UniProt accessions) are a typical case: check a few of them on the website of the resource.

## Step 2: search for a tool

For each question, find out which resource holds the answer, then search for a way to give your agent access to it:

- An **MCP server**: a service exposing tools (functions) that the agent can call. A *remote* server is just a URL, nothing to install.
- A **skill**: a folder with a `SKILL.md` file of instructions, and often scripts, that the agent reads when it needs them. It is downloaded next to your agent.

Where to search:

| Registry | What |
| --- | --- |
| [biocontext.ai/registry](https://biocontext.ai/registry) | MCP servers for biomedical resources |
| [github.com/dbcls/remote-mcp-servers](https://github.com/dbcls/remote-mcp-servers) | Curated list of remote MCP servers for life sciences, regularly re-verified |
| [registry.modelcontextprotocol.io](https://registry.modelcontextprotocol.io) | Official MCP registry, all domains |
| [github.com/mcp](https://github.com/mcp) | MCP registry curated by GitHub |
| [skills.sh](https://www.skills.sh) | Skills registry, all domains |
| [github.com/google-deepmind/science-skills](https://github.com/google-deepmind/science-skills) | Skills for 30+ biological databases and tools |

The website of the resource itself is also a good place to look: many databases now document an official MCP server.

Prefer, in this order:

1. A server run by the resource provider itself, remote, without authentication
2. A community server or skill whose code is public and that you had a look at
3. Anything else, only if you understand what it does

> [!CAUTION]
>
> An MCP server or a skill is third-party content that your agent will trust: tool descriptions and `SKILL.md` files are instructions given to the LLM, and skill scripts run on your machine with your permissions. Read them before installing, as you would for any script found online.

## Step 3: add a MCP server

Add the server to the `mcp` section of [`opencode.jsonc`](opencode.jsonc). A remote server only needs a name and its URL:

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "mcp": {
    "myserver": {
      "type": "remote",
      "url": "https://example.org/mcp",
      "enabled": true
    }
  }
}
```

`opencode mcp add` does the same through a few prompts. Then check that the server is connected, and restart OpenCode to load its tools:

```sh
opencode mcp list
```

Each server adds the description of all its tools to every request sent to the LLM. With many servers the LLM gets slower, more expensive, and picks the wrong tool more often: set `"enabled": false` on the servers you do not need for the current question.

## Step 4: add a skill

OpenCode loads the skills found in `.opencode/skills/<skill-name>/SKILL.md` in this folder (or in `~/.config/opencode/skills/` for all your projects). The folder name must be the same as the `name` field at the top of the `SKILL.md`.

Install a skill from a GitHub repository with the [`skills`](https://www.skills.sh) command:

```sh
npx skills add <github-org>/<repository> --skill <skill-name> -a opencode
```

Or without it, by copying the skill folder yourself:

```sh
git clone --depth 1 https://github.com/<github-org>/<repository> /tmp/skills-repo
mkdir -p .opencode/skills
cp -r /tmp/skills-repo/<path-to-skill-folder> .opencode/skills/<skill-name>
```

Restart OpenCode, then ask `which skills do you have?` to check it is seen.

Skills often run Python scripts with [`uv`](https://docs.astral.sh/uv/). If `uv --version` fails in the terminal, install it:

```sh
pip install uv
```

Unlike MCP tools, only the name and description of a skill are sent to the LLM, the rest is read when the agent decides to use it.

## Step 5: ask again

Ask the same questions in a new conversation, this time without the line of step 1. In [`answers.md`](answers.md), note for each question:

- Which tools were called, and how many calls it took
- What changed in the answer: numbers, identifiers, sources
- Whether you can check the answer on the website of the resource

## Discussion

- For which questions was the first answer already good enough? For which was it wrong without saying so?
- Did the agent always pick the right tool? What happens when two servers offer similar tools?
- MCP server or skill: which was easier to find, to install, to trust? What does each cost in context size?
- Databases are updated: the same question will give another answer after the next release. How would you record which version an answer comes from?

## Bonus

- Ask question 1 or 4 without any tool, and without the line of step 1: let the agent use the shell. Does it get there by calling the API of the resource itself? In how many steps, compared to using the tool?
- Chain tools in one question: take the top target of question 2, and ask for its high-confidence interaction partners, and the reactions it catalyzes
- Add a server that needs an API key, passed in a header, for example the [Hugging Face MCP server](https://huggingface.co/mcp?login)
- Compare two models on the same question with `/models`: number of tool calls, mistakes in the tool arguments, final answer
- Find a question from your own research that the agent cannot answer, then the tool that fixes it

## Solution

[`solution/`](solution) lists the tools to use for each question, with the complete config, the script installing the skill, and the expected answers.
