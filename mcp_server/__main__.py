"""Entry point: `python -m mcp_server` runs the server over stdio."""
from mcp_server.server import server

if __name__ == "__main__":
    server.run("stdio")
