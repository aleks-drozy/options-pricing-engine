"""MCP server exposing the options-pricing-engine to MCP agents.

The engine (engine/, market/, validation/) is untouched by this package -
this is a delivery layer. See mcp_server/verify.py for the differentiator:
every tool response carries a per-call Receipt proving the number it just
returned against the caller's exact parameters.
"""
