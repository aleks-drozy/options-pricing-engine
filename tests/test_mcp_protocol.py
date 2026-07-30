"""Real MCP protocol round-trip: in-memory client/server streams, a genuine
ClientSession talking JSON-RPC to the server's lowlevel Server.run() loop -
not a shortcut through MCPServer.call_tool(). This is the layer an actual
MCP client (Claude Desktop, etc.) exercises: tool discovery via
list_tools(), argument validation errors surfacing as is_error=True results
with text content (not raised exceptions), and structured_content matching
the pydantic output models.
"""
import asyncio
import json

import pytest

pytest.importorskip("mcp")

from mcp import ClientSession
from mcp.shared.memory import create_client_server_memory_streams

from mcp_server.server import server


async def _run_round_trip(coro_body):
    async with create_client_server_memory_streams() as (client_streams, server_streams):
        client_read, client_write = client_streams
        server_read, server_write = server_streams

        async def run_server():
            await server._lowlevel_server.run(
                server_read, server_write,
                server._lowlevel_server.create_initialization_options(),
            )

        server_task = asyncio.create_task(run_server())
        try:
            async with ClientSession(client_read, client_write) as session:
                await session.initialize()
                return await coro_body(session)
        finally:
            server_task.cancel()
            try:
                await server_task
            except asyncio.CancelledError:
                pass


def test_list_tools_exposes_all_five():
    async def body(session):
        result = await session.list_tools()
        return {t.name for t in result.tools}

    names = asyncio.run(_run_round_trip(body))
    assert names == {"price_option", "compute_greeks", "implied_vol",
                      "scenario_analysis", "portfolio_greeks"}


def test_tools_are_marked_read_only():
    async def body(session):
        result = await session.list_tools()
        return {t.name: t.annotations for t in result.tools}

    annotations = asyncio.run(_run_round_trip(body))
    for name, ann in annotations.items():
        assert ann is not None and ann.read_only_hint is True, f"{name} missing readOnlyHint"


def test_call_tool_round_trip_structured_content():
    async def body(session):
        return await session.call_tool("price_option", {"S": 100, "K": 100, "T": 1.0, "r": 0.05, "sigma": 0.2})

    result = asyncio.run(_run_round_trip(body))
    assert result.is_error is False
    assert result.structured_content["price"] == pytest.approx(10.450583572185565, rel=1e-9)
    assert result.structured_content["verification"]["all_passed"] is True


def test_call_tool_error_becomes_is_error_result_not_exception():
    async def body(session):
        return await session.call_tool("price_option", {
            "S": 100, "K": 100, "T": 1.0, "r": 0.05, "sigma": 0.2,
            "method": "mc", "style": "american",
        })

    result = asyncio.run(_run_round_trip(body))
    assert result.is_error is True
    assert "does not support style='american'" in result.content[0].text


def test_call_tool_invalid_argument_is_rejected_at_protocol_boundary():
    async def body(session):
        return await session.call_tool("price_option", {"S": -100, "K": 100, "T": 1.0, "r": 0.05, "sigma": 0.2})

    result = asyncio.run(_run_round_trip(body))
    assert result.is_error is True


def test_scenario_analysis_round_trip_with_nested_objects():
    async def body(session):
        return await session.call_tool("scenario_analysis", {
            "base": {"S": 100, "K": 100, "T": 0.5, "r": 0.05, "sigma": 0.2},
            "shocks": {"spot_pct": [-10, 0, 10]},
        })

    result = asyncio.run(_run_round_trip(body))
    assert result.is_error is False
    assert len(result.structured_content["grid"]) == 3


def test_portfolio_greeks_round_trip_with_leg_list():
    async def body(session):
        return await session.call_tool("portfolio_greeks", {
            "positions": [
                {"underlying": "SPY", "S": 450, "K": 460, "T": 0.05, "r": 0.05,
                 "sigma": 0.15, "kind": "call", "quantity": -1},
                {"underlying": "SPY", "S": 450, "K": 440, "T": 0.05, "r": 0.05,
                 "sigma": 0.18, "kind": "put", "quantity": -1},
            ],
        })

    result = asyncio.run(_run_round_trip(body))
    assert result.is_error is False
    assert result.structured_content["total_delta_is_meaningful"] is True


def test_implied_vol_round_trip():
    async def body(session):
        return await session.call_tool("implied_vol", {
            "price": 10.450583572185565, "S": 100, "K": 100, "T": 1.0, "r": 0.05,
        })

    result = asyncio.run(_run_round_trip(body))
    assert result.is_error is False
    assert result.structured_content["status"] == "ok"
    assert result.structured_content["implied_vol"] == pytest.approx(0.2, abs=1e-5)


def test_input_schema_is_flat_not_wrapped():
    """Regression guard: price_option's arguments must appear as top-level
    schema properties (S, K, T, ...), not nested under one wrapper key -
    see schemas.py's module docstring for why this matters for MCP clients."""
    async def body(session):
        result = await session.list_tools()
        price_option = next(t for t in result.tools if t.name == "price_option")
        return price_option.input_schema

    schema = asyncio.run(_run_round_trip(body))
    props = schema["properties"]
    assert "S" in props and "K" in props and "T" in props
    assert "inp" not in props, "arguments were wrapped instead of flattened: " + json.dumps(schema)


def test_price_option_steps_and_n_paths_are_bounded_in_advertised_schema():
    """Regression guard: steps/n_paths must carry their min/max in the
    ADVERTISED MCP tool schema, not just be enforced by an internal model an
    MCP client never sees - schemas.py already declared ge=1/le=20_000 and
    ge=2/le=5_000_000 for a different input model these tools didn't use."""
    async def body(session):
        result = await session.list_tools()
        price_option = next(t for t in result.tools if t.name == "price_option")
        return price_option.input_schema

    schema = asyncio.run(_run_round_trip(body))
    props = schema["properties"]
    assert props["steps"]["maximum"] == 20_000, json.dumps(schema)
    assert props["steps"]["minimum"] == 1
    assert props["n_paths"]["maximum"] == 5_000_000
    assert props["n_paths"]["minimum"] == 2


def test_compute_greeks_steps_is_bounded_in_advertised_schema():
    async def body(session):
        result = await session.list_tools()
        compute_greeks = next(t for t in result.tools if t.name == "compute_greeks")
        return compute_greeks.input_schema

    schema = asyncio.run(_run_round_trip(body))
    props = schema["properties"]
    assert props["steps"]["maximum"] == 20_000, json.dumps(schema)
    assert props["steps"]["minimum"] == 1
