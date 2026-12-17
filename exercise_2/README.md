# Exercise 2: build your own MCP server and agent

In [exercise 1](../exercise1) the questions were answered by MCP servers and skills plugged in OpenCode. Here you write both sides yourself in one notebook: a MCP server with 2 tools wrapping an API, and the agent, a LLM calling these tools in a loop.

There are 3 versions of the notebook:

| Notebook | Question of exercise 1 | API | Agent |
| --- | --- | --- | --- |
| [`exercise2.ipynb`](exercise2.ipynb) | 4, the only one without a MCP server | gnomAD | Loop written by hand |
| [`exercise2-pydanticai.ipynb`](exercise2-pydanticai.ipynb) | 4 | gnomAD | [PydanticAI](https://ai.pydantic.dev) |
| [`exercise2-string.ipynb`](exercise2-string.ipynb) | 1 | STRING | Loop written by hand |

Open a notebook in JupyterLab and run the cells from the top.

The notebooks install what they need: the official [MCP Python SDK](https://py.sdk.modelcontextprotocol.io) version 2 for the server and the client, `requests` to call the API, and `openai` or `pydantic-ai-slim` to call the LLM. The server, the client and the agent run in the kernel of the notebook, there is no other process to start.

The LLM is set in the first cells: an OpenAI-compatible endpoint, its API key read from the `LLM_API_KEY` environment variable, and a model name.

The gnomAD API refuses requests after about 10 per minute from the same address, shared by everyone working in the same JupyterLab. The gnomAD notebooks keep the results in memory and wait when a request is refused.
