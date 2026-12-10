"""Runtime setup and API configuration (OpenAI + Tavily)."""



# ── 📦 All notebook-side imports in one place ────────────────────────────────
# (The MCP server file written below keeps its own imports because %%writefile
#  creates a standalone .py that runs in a separate process.)
import os, sys, re, json, time, socket, subprocess, zipfile, asyncio, warnings
from typing import TypedDict, Annotated, List, Literal
import operator

import nest_asyncio
from IPython.display import Image, display
nest_asyncio.apply()          # allows nested event loops in Jupyter/IPython environments
warnings.filterwarnings("ignore")

# LangChain / LangGraph / MCP
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition

print("✅ All imports ready")


# ── API configuration ─────────────────────────────────────────────────────────
# Reads config.json (copy config.example.json) or falls back to environment
# variables that are already set. Never commit config.json.
CONFIG_PATH = os.environ.get("CONFIG_PATH", "config.json")
config = {}
if os.path.exists(CONFIG_PATH):
    with open(CONFIG_PATH, "r") as f:
        config = json.load(f)

for env_name, key in (("OPENAI_API_KEY", "API_KEY"),
                      ("OPENAI_API_BASE", "OPENAI_API_BASE"),
                      ("TAVILY_API_KEY", "TAVILY_API_KEY")):
    if config.get(key):
        os.environ[env_name] = config[key]

if not os.environ.get("OPENAI_API_KEY"):
    raise RuntimeError("OPENAI_API_KEY is not set: add it to config.json or your environment.")
