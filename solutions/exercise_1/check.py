# /// script
# requires-python = ">=3.11"
# dependencies = ["mcp >=1.15.0", "httpx"]
# ///
"""Check the MCP servers of the solution, and print the current answers to the 4 questions.

Run it before the course, databases are updated and the expected answers change:
    uv run solutions/exercise_1/check.py
"""

import asyncio
import json
import re
from pathlib import Path

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

HERE = Path(__file__).parent
DATA = HERE.parents[1] / "exercise_1" / "data"


def load_servers() -> dict[str, str]:
    """Read the MCP servers URLs from opencode.jsonc (full-line comments removed)."""
    text = re.sub(r"^\s*//.*$", "", (HERE / "opencode.jsonc").read_text(), flags=re.MULTILINE)
    return {name: server["url"] for name, server in json.loads(text)["mcp"].items()}


async def call(url: str, tool: str | None = None, args: dict | None = None):
    """Call a tool on a MCP server and parse its JSON result, or list the tools when no tool is given."""
    async with streamablehttp_client(url) as (read, write, _), ClientSession(read, write) as session:
        await session.initialize()
        if tool is None:
            return [t.name for t in (await session.list_tools()).tools]
        res = await session.call_tool(tool, arguments=args or {})
        return json.loads(res.content[0].text)


def http_json(url: str, body: dict | None = None):
    """GET, or POST when a JSON body is given, and parse the JSON response."""
    res = httpx.post(url, json=body, timeout=60) if body else httpx.get(url, timeout=60)
    res.raise_for_status()
    return res.json()


async def main() -> None:
    servers = load_servers()

    # 1. Each server answers and exposes tools
    print("# MCP servers")
    for name, url in servers.items():
        try:
            tools = await call(url)
            print(f"OK   {name:12} {len(tools):3} tools  {url}")
        except Exception as e:  # noqa: BLE001
            print(f"FAIL {name:12} {url}: {e}")

    # 2. Reference tool calls for each question
    genes = "%0d".join((DATA / "genes.txt").read_text().split())
    r = (await call(servers["string"], "string_ppi_enrichment", {"identifiers": genes, "species": "9606"}))["results"][0]
    k = (await call(servers["string"], "string_enrichment", {"proteins": genes, "species": "9606", "expand_category": "KEGG"}))[
        "results"
    ][0]
    print("\n# Q1 STRING enrichment")
    print(
        f"{r['number_of_nodes']} nodes, {r['number_of_edges']} edges, {r['expected_number_of_edges']} expected, p={r['p_value']}"
    )
    print(f"{k['term']} {k['description']}: {k['number_of_genes']} genes, FDR={k['fdr']}")

    query = """query { meta { dataVersion { year month } } disease(efoId: "MONDO_0006559") { associatedTargets(page: {index: 0, size: 5}) {
      count rows { score target { approvedSymbol } datatypeScores { id score } } } } }"""
    ot = (await call(servers["opentargets"], "query_open_targets_graphql", {"query_string": query}))["data"]
    print(
        f"\n# Q2 Open Targets {ot['meta']['dataVersion']['year']}.{ot['meta']['dataVersion']['month']}, hidradenitis suppurativa"
    )
    for row in ot["disease"]["associatedTargets"]["rows"]:
        evidence = ", ".join(f"{d['id']} {d['score']:.2f}" for d in sorted(row["datatypeScores"], key=lambda d: -d["score"]))
        print(f"  {row['target']['approvedSymbol']:7} {row['score']:.3f}  {evidence}")

    sparql = """PREFIX CHEBI: <http://purl.obolibrary.org/obo/CHEBI_>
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
} ORDER BY ?gene"""
    res = await call(
        servers["expasy"], "execute_sparql_query", {"sparql_query": sparql, "endpoint_url": "https://sparql.uniprot.org/sparql/"}
    )
    rhea = """PREFIX CHEBI: <http://purl.obolibrary.org/obo/CHEBI_>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX rh: <http://rdf.rhea-db.org/>
SELECT DISTINCT ?accession ?equation WHERE {
  ?reaction rdfs:subClassOf rh:Reaction ; rh:accession ?accession ; rh:equation ?equation ;
    rh:side/rh:contains/rh:compound/rh:chebi CHEBI:16796 .
} ORDER BY ?accession"""
    reactions = await call(
        servers["expasy"], "execute_sparql_query", {"sparql_query": rhea, "endpoint_url": "https://sparql.rhea-db.org/sparql/"}
    )
    print("\n# Q3 Expasy, Rhea reactions involving melatonin")
    for b in reactions["results"]["bindings"]:
        print(f"  {b['accession']['value']}  {b['equation']['value']}")
    print("Catalyzed by reviewed human proteins:")
    for b in res["results"]["bindings"]:
        ids = [b[v]["value"].rsplit("/", 1)[-1] for v in ("protein", "reaction")]
        print(f"  {b['gene']['value']} {ids[0]}  RHEA:{ids[1]}  {b['equation']['value']}")

    # 3. Question 4 is answered with a skill, its script calls this API
    gql = """query { variant(variantId: "2-66523432-G-T", dataset: gnomad_r4) { genome {
      ac an af homozygote_count populations { id ac an } } } }"""
    g = http_json("https://gnomad.broadinstitute.org/api", {"query": gql})["data"]["variant"]["genome"]
    # Keep the genetic ancestry groups: not the sex groups (XX), their subsets (nfe_XX), or the HGDP and 1KG samples (hgdp:french)
    pops = sorted((p["ac"] / p["an"], p["id"]) for p in g["populations"] if p["id"].isalpha() and p["id"].islower() and p["an"])
    print("\n# Q4 gnomAD v4, rs113851554")
    print(f"AC={g['ac']} AN={g['an']} AF={g['af']:.4f} homozygotes={g['homozygote_count']}")
    print("  " + ", ".join(f"{pop} {af:.4f}" for af, pop in reversed(pops)))


if __name__ == "__main__":
    asyncio.run(main())
