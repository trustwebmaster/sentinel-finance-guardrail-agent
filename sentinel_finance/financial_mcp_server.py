"""FastMCP server exposing the five financial research tools (stock price, stock history, news search, sentiment analysis and RAG over private analyst reports). Runs as its own process."""

import os, json, re
from datetime import datetime
import yfinance as yf
from mcp.server.fastmcp import FastMCP
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.tools.tavily_search import TavilySearchResults

# ── FastMCP server (host/port live in the constructor, NOT in mcp.run) ────────
mcp = FastMCP("financial-tools", host="127.0.0.1", port=8765)

OPENAI_KEY  = os.environ.get("OPENAI_API_KEY")
OPENAI_BASE = os.environ.get("OPENAI_API_BASE")
DATA_DIR    = os.environ.get("MCP_DATA_DIR",
                             os.path.join(os.getcwd(), "Companies-AI-Initiatives"))

def build_llm(max_tokens=None):
    return ChatOpenAI(model="gpt-4o-mini", temperature=0, max_tokens=max_tokens,
                      openai_api_key=OPENAI_KEY, openai_api_base=OPENAI_BASE)

# =============================================================================
# =============================================================================
# This runs once at server startup and indexes all analyst PDFs into an
# in-memory ChromaDB collection so every tool can query it later.
# Steps:
#   1. Load all PDFs from DATA_DIR with PyPDFDirectoryLoader.
#   2. Split pages into chunks: RecursiveCharacterTextSplitter with tiktoken
#      encoder "cl100k_base", chunk_size=1000, chunk_overlap=200.
#   3. Create OpenAIEmbeddings using model "text-embedding-3-small".
#   4. Build an in-memory Chroma vectorstore from chunks (collection_name="AI_Initiatives").
#   5. Create a retriever: search_type="similarity", k=10.

print("Building in-memory RAG knowledge base ...")

pdf_loader    = PyPDFDirectoryLoader(DATA_DIR)
text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    encoding_name="cl100k_base", chunk_size=1000, chunk_overlap=200)
doc_chunks    = text_splitter.split_documents(pdf_loader.load())
embeddings    = OpenAIEmbeddings(model="text-embedding-3-small",
                                 openai_api_key=OPENAI_KEY, openai_api_base=OPENAI_BASE)
vectorstore   = Chroma.from_documents(doc_chunks, embeddings,
                                      collection_name="AI_Initiatives")
retriever     = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 10})
# ────────────

print(f"RAG ready - {len(doc_chunks)} chunks indexed")

tavily_search = TavilySearchResults(max_results=5, search_depth="advanced", include_answer=True)


# =============================================================================
# 🛠️  MCP TOOLS  — every tool returns a JSON string
# =============================================================================

# ── Tool 1: get_stock_price ────────────────────────────────────────
# It must return a JSON string containing:
#   ticker, current_price, currency, day_high, day_low,
#   volume, market_cap, company_name, timestamp, status
# Use yf.Ticker(ticker.upper()).info to fetch live data.
@mcp.tool()
def get_stock_price(ticker: str) -> str:
    """Return the current price, day range, volume and market cap for a ticker (e.g. 'AAPL')."""
    try:
        info  = yf.Ticker(ticker.upper()).info
        price = info.get("currentPrice") or info.get("regularMarketPrice") or info.get("previousClose")
        return json.dumps({
            "ticker":        ticker.upper(),
            "current_price": price,
            "currency":      info.get("currency", "USD"),
            "day_high":      info.get("dayHigh"),
            "day_low":       info.get("dayLow"),
            "volume":        info.get("volume"),
            "market_cap":    info.get("marketCap"),
            "company_name":  info.get("longName", ticker.upper()),
            "timestamp":     datetime.now().isoformat(),
            "status":        "success",
        })
        # ──────────
    except Exception as e:
        return json.dumps({"ticker": ticker.upper(), "status": "error", "error": str(e)})


# ── Tool 2: get_stock_history ──────────────────────────────────────
# Use yf.Ticker(ticker.upper()).history(period=period) to fetch OHLCV data.
# Return JSON with: ticker, period, start_date, end_date, start_price, end_price,
#   return_pct, high, low, avg_volume, data_points, status
@mcp.tool()
def get_stock_history(ticker: str, period: str = "3y") -> str:
    """Return historical performance and total return % over a period ('1y','3y','5y', ...). Use '3y' for 3-year analysis."""
    try:
        hist = yf.Ticker(ticker.upper()).history(period=period)
        if hist.empty:
            return json.dumps({"ticker": ticker.upper(), "status": "error",
                               "error": f"No historical data returned for period '{period}'"})
        start_price = float(hist["Close"].iloc[0])
        end_price   = float(hist["Close"].iloc[-1])
        return_pct  = (end_price - start_price) / start_price * 100
        return json.dumps({
            "ticker":      ticker.upper(),
            "period":      period,
            "start_date":  str(hist.index[0].date()),
            "end_date":    str(hist.index[-1].date()),
            "start_price": round(start_price, 2),
            "end_price":   round(end_price, 2),
            "return_pct":  round(return_pct, 2),
            "high":        round(float(hist["High"].max()), 2),
            "low":         round(float(hist["Low"].min()), 2),
            "avg_volume":  int(hist["Volume"].mean()),
            "data_points": int(len(hist)),
            "status":      "success",
        })
        # ──────────
    except Exception as e:
        return json.dumps({"ticker": ticker.upper(), "status": "error", "error": str(e)})


# ── Tool 3: search_financial_news ───────────────────────────────────
# Call tavily_search.invoke({"query": query}) and return its result as a JSON string.
@mcp.tool()
def search_financial_news(query: str) -> str:
    """Search real-time financial news via Tavily (e.g. 'Microsoft AI initiatives 2024'). Returns recent articles."""
    try:
        results = tavily_search.invoke({"query": query})
        return json.dumps(results, default=str)
        # ──────────
    except Exception as e:
        return json.dumps([{"status": "error", "error": str(e)}])


# ── Tool 4: analyze_sentiment ──────────────────────────────────────
# Build a prompt asking gpt-4o-mini to return ONLY this JSON:
#   {"sentiment":"positive|negative|neutral","score":0.0-1.0,"confidence":0.0-1.0,"reasoning":"brief"}
# Strip ```json ... ``` code fences before calling json.loads().
@mcp.tool()
def analyze_sentiment(text: str) -> str:
    """Analyze sentiment of financial text. Returns label (positive/negative/neutral), score 0-1, confidence and reasoning."""
    try:
        sentiment_prompt = """You are a financial sentiment analyst.
Analyze the sentiment of the financial text supplied by the user.
Respond with ONLY this JSON object and absolutely nothing else (no code fences, no commentary):
{"sentiment":"positive|negative|neutral","score":0.0-1.0,"confidence":0.0-1.0,"reasoning":"brief explanation"}
Where score means: 0.0 = extremely negative, 0.5 = neutral, 1.0 = extremely positive."""
        response = build_llm(max_tokens=300).invoke(
            [SystemMessage(content=sentiment_prompt), HumanMessage(content=text)])
        raw = response.content.strip()
        raw = re.sub(r"^```(?:json)?\s*", "", raw)   # strip opening ```json fence if present
        raw = re.sub(r"\s*```$", "", raw)            # strip closing ``` fence if present
        return json.dumps(json.loads(raw))
        # ──────────
    except Exception as e:
        return json.dumps({"sentiment": "neutral", "score": 0.5, "confidence": 0.0,
                           "reasoning": "Sentiment model unavailable.", "status": "error", "note": str(e)})


# ── Tool 5: query_private_database ────────────────────────────────
# Steps:
#   1. Write a system prompt: answer ONLY from context, cite source company,
#      reply "I don't know" when the answer is not in context.
#   2. Use retriever.invoke(query) to fetch the top-k context chunks.
#   3. Join chunk texts into a single context string.
#   4. Call build_llm(max_tokens=1000) with [SystemMessage(...), HumanMessage(...)]
#      and return the .content string.
@mcp.tool()
def query_private_database(query: str) -> str:
    """RAG over PRIVATE analyst reports. Ask about company AI initiatives / research areas (e.g. 'What AI projects is Microsoft working on?'). You may ask about several companies in one query. Answers are grounded in the reports with citations."""
    try:
        rag_system_prompt = """You are a research assistant for private analyst reports covering GOOGL, MSFT, IBM, NVDA and AMZN.
Rules:
1. Answer ONLY from the information in the provided context — never use outside knowledge.
2. Summarise and paraphrase in your own words; do NOT reproduce long verbatim passages from the reports.
3. Cite the source company for every point you make, e.g. (Source: NVDA analyst report).
4. If the answer is not present in the context, reply exactly: "I don't know"."""
        docs    = retriever.invoke(query)
        context = ". ".join(d.page_content for d in docs)
        response = build_llm(max_tokens=1000).invoke([
            SystemMessage(content=rag_system_prompt),
            HumanMessage(content=f"Context:\n{context}\n\nQuestion: {query}"),
        ])
        return response.content
        # ──────────
    except Exception as e:
        return f"Error querying private database: {str(e)}"


# ── Run over streamable HTTP → endpoint http://127.0.0.1:8765/mcp ────────────
if __name__ == "__main__":
    mcp.run(transport="streamable-http")
