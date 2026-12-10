"""Launches the financial MCP server as a subprocess and loads its tools over streamable HTTP."""

import asyncio
import os
import socket
import subprocess
import sys
import time
from langchain_mcp_adapters.client import MultiServerMCPClient

from .data import DATA_DIR
from . import config  # noqa: F401  (loads API keys and runtime setup)


# ── 🚀 Launch the MCP server as a subprocess ───────────────────────────────────
def wait_for_port(host: str, port: int, timeout: float = 90.0) -> bool:
    """Poll a TCP port until the server accepts connections, or time out.
    Timeout is generous (90s) because the server builds the RAG index on startup."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=1):
                return True
        except OSError:
            time.sleep(0.5)
    return False



#############################################
# 🧹 Port-kill guard: free 8765 so re-running this cell never binds a stale server.
#############################################

if __import__("platform").system() == "Windows":
    subprocess.run(
        ["powershell", "-Command",
         "Get-NetTCPConnection -LocalPort 8765 -ErrorAction SilentlyContinue | "
         "Select-Object -ExpandProperty OwningProcess | "
         "ForEach-Object { Stop-Process -Id $_ -Force -ErrorAction SilentlyContinue }"],
        capture_output=True)
else:
    os.system("fuser -k 8765/tcp 2>/dev/null")
time.sleep(1)

#############################################
#############################################
#############################################


# Log to a file (never a PIPE - a chatty server can deadlock on a full pipe buffer).
server_log = open("mcp_server.log", "w")

# Pass keys + data dir to the server process via its environment.
server_env = {**os.environ, "MCP_DATA_DIR": DATA_DIR}

mcp_server_process = subprocess.Popen(
    [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "financial_mcp_server.py")],
    stdout=server_log, stderr=subprocess.STDOUT, env=server_env)

time.sleep(2)  # brief pause so an immediate crash is observable
if mcp_server_process.poll() is not None:      # fail fast if it died on startup
    server_log.close()
    raise RuntimeError("financial_mcp_server.py exited immediately.\nLOG:\n" + open("mcp_server.log").read())

if not wait_for_port("127.0.0.1", 8765):        # wait until the HTTP endpoint is live
    mcp_server_process.terminate(); server_log.close()
    raise RuntimeError("MCP server did not come up in time.\nLOG:\n" + open("mcp_server.log").read())

print("✅ MCP server is up on http://127.0.0.1:8765/mcp")


# ── 🔌 Connect the MCP client and load the tools over streamable HTTP ─────────
# NOTE: server transport "streamable-http"  ↔  client transport "streamable_http"
#       (the hyphen vs. underscore difference is expected - two different libraries).
mcp_client = MultiServerMCPClient({
    "financial": {"url": "http://127.0.0.1:8765/mcp", "transport": "streamable_http"}
})

MCP_TOOLS = asyncio.run(mcp_client.get_tools())          # ⚠️ MCP HTTP tools are async-only

EXPECTED_TOOLS = {"get_stock_price", "get_stock_history", "search_financial_news",
                  "analyze_sentiment", "query_private_database"}
loaded = {t.name for t in MCP_TOOLS}
assert EXPECTED_TOOLS.issubset(loaded), f"Expected {EXPECTED_TOOLS}, loaded {loaded}"
print(f"✅ Loaded {len(MCP_TOOLS)} MCP tools: {sorted(loaded)}")
