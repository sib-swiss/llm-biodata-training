# Practical: find the right tool for your agent

A coding agent with an LLM and web access answers general biology questions well. It does much worse when the answer has to be **computed** from a database (an enrichment, a count, a query across two databases), or sits behind a web application that a search engine does not index (association scores, allele frequencies).

In this practical you get 4 such questions. For each one you will:

1. Ask the agent as it is, and write down what it answers
2. Search for an **MCP server** or a **skill** that gives access to the right resource
3. Add it to the agent
4. Ask again, and compare

You use [OpenCode](https://opencode.ai), already installed in your JupyterLab and configured with an LLM. Everything is done from the JupyterLab interface and from OpenCode itself, you do not need to type commands in a terminal.

| File | Content |
| --- | --- |
| [`worksheet.md`](worksheet.md) | The 4 questions, and the tables to fill in with your answers |
| [`opencode.jsonc`](opencode.jsonc) | Project config for OpenCode, where you add the MCP servers and the skills |
| [`data/genes.txt`](data/genes.txt) | Gene list for question 1 |

## Setup

### 1. Get the course material

In the JupyterLab menu, click `Git` > `Clone a Repository`. A window named **Clone a repo** opens:

1. In the field `Enter the URI of the remote Git repository`, paste:

   ```
   https://github.com/sib-swiss/llm-biodata-training.git
   ```

2. Leave the box `Download the repository` ticked
3. Click the blue `Clone` button

A folder `llm-biodata-training` appears in the file browser on the left. It contains the folder `exercise_1` of this practical.

### 2. Start OpenCode

In the JupyterLab Launcher, click on `OpenCode`. A window named **Choose start directory for opencode** opens:

1. Double-click on the folder `llm-biodata-training`, then on `exercise_1`
2. Check that the path shown is `/ llm-biodata-training / exercise_1 /`
3. Confirm

> [!IMPORTANT]
>
> OpenCode reads `opencode.jsonc` and the skills from the folder it is started in. Always start it from `exercise_1`, otherwise it will not see the tools you add.

### 3. Get around in OpenCode

You type your question at the bottom and press `Enter`. Commands start with `/`:

| Action | How |
| --- | --- |
| Start a new conversation | `/new` |
| Pick another model | `/models` |
| List the MCP servers and their status | `/mcp` |
| List the skills | `/skills` |
| Attach a file to your message | `@data/genes.txt` |
| Quit | `ctrl+c` |

**Restart OpenCode** means: quit with `ctrl+c`, then start it again. You will do it each time you change `opencode.jsonc`.

Type `/mcp` to check that no MCP server is configured yet.

## Models

The model answering you is the **agentic model served through LiteLLM**. It is selected by default, there is nothing to configure.

You can also use **DeepSeek v4.1 Flash**: type `/models` and pick it in the list. It is a smaller and faster model, interesting to compare.

Answers differ from one model to the other: write the model you used at the top of [`worksheet.md`](worksheet.md).

## Questions

The 4 questions are in [`worksheet.md`](worksheet.md), with hints, and the tables for your answers. Open it with a double-click in the file browser, and keep it open next to OpenCode: you copy the questions from it, and write your answers in it.

Questions 1 to 3 are best answered with MCP servers, question 4 with a skill. They are independent, start with the one you prefer.

## Step 1: ask without tools

Ask each question in a new conversation (`/new`). The worksheet gives a line to put in front of the question, so the agent behaves like a regular chat assistant.

Write the answers in the worksheet. For each one, note:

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

1. In the file browser, double-click on [`opencode.jsonc`](opencode.jsonc) to open it in the editor
2. Add the server in the `mcp` section. A remote server only needs a name of your choice and its URL:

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

3. Save the file (`File` > `Save`)
4. Restart OpenCode, and type `/mcp`: the server must be listed as connected

To add a second server, put a comma after the closing `}` of the first one, and add the new one below, inside the `mcp` section.

Each server adds the description of all its tools to every request sent to the LLM. With many servers the LLM gets slower, more expensive, and picks the wrong tool more often: set `"enabled": false` on the servers you do not need for the current question.

## Step 4: add a skill

A skill is a folder of files, so it has to be downloaded first. Then, as for a MCP server, one line in the config tells OpenCode where it is.

1. Download the repository holding the skill, in the same way as the course material: click on the folder icon at the top of the file browser to go back to the top folder, then `Git` > `Clone a Repository`, and paste the address of the repository, for example:

   ```
   https://github.com/google-deepmind/science-skills.git
   ```

   A folder `science-skills` appears next to `llm-biodata-training`. Its `skills` folder has one folder per skill.

2. Open [`opencode.jsonc`](opencode.jsonc), and add the path of that `skills` folder in the `skills` section. The path is given from the `exercise_1` folder, `../..` goes 2 folders up:

   ```jsonc
   {
     "$schema": "https://opencode.ai/config.json",
     "mcp": {},
     "skills": {
       "paths": ["../../science-skills/skills"]
     }
   }
   ```

3. Save the file
4. Restart OpenCode, and type `/skills`: the skills of the repository must be listed

Unlike MCP tools, only the name and description of a skill are sent to the LLM, the rest is read when the agent decides to use it. This is why adding a repository of 30 skills costs little.

Skills often run Python scripts with [`uv`](https://docs.astral.sh/uv/), already installed in your JupyterLab.

## Step 5: ask again

Ask the same questions in a new conversation, this time without the line of step 1. In the worksheet, note for each question:

- Which tools were called, and how many calls it took
- What changed in the answer: numbers, identifiers, sources
- Whether you can check the answer on the website of the resource

## Discussion

- For which questions was the first answer already good enough? For which was it wrong without saying so?
- Did the agent always pick the right tool? What happens when two servers offer similar tools?
- MCP server or skill: which was easier to find, to install, to trust? What does each cost in context size?
- Databases are updated: the same question will give another answer after the next release. How would you record which version an answer comes from?

## Bonus

- Ask question 1 or 4 without any tool, and without the line of step 1: the agent is then free to write and run code. Does it get there by calling the API of the resource itself? In how many steps, compared to using the tool?
- Chain tools in one question: take the top target of question 2, and ask for its high-confidence interaction partners, and the reactions it catalyzes
- Add a server that needs an API key, passed in a header, for example the [Hugging Face MCP server](https://huggingface.co/mcp?login)
- Compare the 2 models on the same question with `/models`: number of tool calls, mistakes in the tool arguments, final answer
- Find a question from your own research that the agent cannot answer, then the tool that fixes it
