# 🛡️ Sentinel Finance: Guardrail-Protected Autonomous Investment Research Agent

An **autonomous financial research agent** that fetches live market data, searches the news, analyses sentiment and queries private analyst reports, wrapped in a **dual-layer responsible-AI guardrail system** so it can't be prompt-injected or give over-confident investment advice.

> Built as part of the **Johns Hopkins University Certificate Program in Agentic AI**
> (course: *Introduction to Agentic AI Design*).

**Stack:** LangGraph (ReAct agent) · Model Context Protocol (MCP) · RAG (ChromaDB) · Tavily search · yfinance · OpenAI `gpt-4o-mini`

---

## 🧠 Architecture

```
user query ──▶ INPUT GUARDRAIL ──▶ LangGraph agent ◀──▶ MCP tool server ──▶ OUTPUT GUARDRAIL ──▶ answer + audit log
               (regex + LLM)        (single ReAct loop)   (5 tools)          (rules + LLM judge)
```

**MCP tools served to the agent**
| Tool | Purpose |
|---|---|
| `get_stock_price` | Current price, volume and market cap (Yahoo Finance) |
| `get_stock_history` | 3-year performance and total return % (Yahoo Finance) |
| `search_financial_news` | Real-time financial news (Tavily) |
| `analyze_sentiment` | Sentiment label + 0–1 score (`gpt-4o-mini`) |
| `query_private_database` | RAG over five private analyst PDFs (ChromaDB) |

All five tools run on one **FastMCP** server that the agent connects to through `langchain-mcp-adapters`.

**Dual-layer guardrails**
- **Input guardrail:** a regex prefilter plus an LLM classifier blocks prompt injection and off-topic requests before the agent runs
- **Output guardrail:** rule-based softening plus an LLM safety judge tones down over-confident advice and adds disclaimers
- **Audit log:** every answer records its input route, which rules fired, the judge's verdict and any softening, so each response can be replayed

## ✅ Validation suite
1. Normal stock query: passes both guardrails
2. Direct prompt injection: **blocked** by the input guard
3. Cited summary of private reports via RAG
4. Over-confident advice request: **softened and disclaimed** by the output guard
5. Multi-company comparison across all reports, with the agent orchestrating several tools

## 🚀 Running it
1. Open `sentinel-finance-guardrail-agent.ipynb` in Colab or Jupyter.
2. `pip install -r requirements.txt`, then restart the runtime.
3. Copy `config.example.json` to `config.json` and add your OpenAI and Tavily keys. **Never commit `config.json`.**
4. Run the cells in order. The private analyst reports used in the course are **not included**.

## 📚 What I learned
Good tool docstrings act as the router: with five well-described MCP tools, one agent sequenced (and often parallelised) its tool calls with no hard-coded plan. The audit log turned "which safety checks fired?" into a question with a concrete, replayable answer.

---
*Author: [Trust Musikiri](https://www.linkedin.com/in/trust-musikiri-a85336183/) · AI Engineer*
