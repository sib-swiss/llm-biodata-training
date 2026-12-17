# Exercise 2: build your own MCP server and agent

In [exercise 1](../exercise_1) question 4 was the only one without a MCP server: gnomAD does not provide one. Here you write it yourself in one notebook, with the agent that uses it: a MCP server with 2 tools wrapping the gnomAD API, and an agent made with [PydanticAI](https://ai.pydantic.dev), a LLM calling these tools in a loop.

| File | Content |
| --- | --- |
| [`exercise_2.ipynb`](exercise_2.ipynb) | Notebook to complete, with 2 `TODO`: one tool of the server, and the agent |
| [`solutions/exercise_2/exercise_2.ipynb`](../solutions/exercise_2/exercise_2.ipynb) | Complete notebook |

Open `exercise_2.ipynb` in JupyterLab and run the cells from the top.

The notebook installs what it needs: the official [MCP Python SDK](https://py.sdk.modelcontextprotocol.io) version 2 for the server and the client, `pydantic-ai-slim` for the agent, `requests` to call the gnomAD API. The server, the client and the agent run in the kernel of the notebook, there is no other process to start.

The LLM is set in the first cells: an OpenAI-compatible endpoint, its API key read from the `LLM_API_KEY` environment variable, and a model name.

The gnomAD API refuses requests after about 10 per minute from the same address, shared by everyone working in the same JupyterLab. The notebook keeps the results in memory and waits when a request is refused.
