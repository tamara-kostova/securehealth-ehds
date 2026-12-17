"""The SPE container has no route out; the proxy forwards two fixed addresses."""

import asyncio
from unittest.mock import MagicMock, patch

import pytest

from apps.spe_provisioner import egress_proxy, provisioner


def test_forwards_are_parsed():
    assert egress_proxy.parse_forwards("8888=spe-abc:8888, 8006=host.docker.internal:8006") == [
        (8888, "spe-abc", 8888),
        (8006, "host.docker.internal", 8006),
    ]


@pytest.mark.parametrize("spec", ["8888", "x=host:1", "8888=host", "8888=:1"])
def test_bad_forward_is_refused(spec):
    with pytest.raises(ValueError):
        egress_proxy.parse_forwards(spec)


def test_proxy_forwards_bytes_both_ways():
    async def scenario():
        async def echo(reader, writer):
            writer.write((await reader.read(100)).upper())
            await writer.drain()
            writer.close()

        target = await asyncio.start_server(echo, "127.0.0.1", 0)
        target_port = target.sockets[0].getsockname()[1]
        front = await asyncio.start_server(
            lambda r, w: egress_proxy._forward("127.0.0.1", target_port, r, w), "127.0.0.1", 0
        )
        reader, writer = await asyncio.open_connection(
            "127.0.0.1", front.sockets[0].getsockname()[1]
        )
        writer.write(b"hello")
        await writer.drain()
        data = await asyncio.wait_for(reader.read(100), timeout=5)
        writer.close()
        front.close()
        target.close()
        return data

    assert asyncio.run(scenario()) == b"HELLO"


@pytest.mark.parametrize(
    "url,expected",
    [
        ("http://host.docker.internal:8006", "host.docker.internal:8006"),
        ("http://llm_gateway:8006", "llm_gateway:8006"),
        # The host's own address would make the proxy forward to itself.
        ("http://localhost:8006", "host.docker.internal:8006"),
        ("http://127.0.0.1:9000", "host.docker.internal:9000"),
    ],
)
def test_gateway_address_as_the_proxy_reaches_it(monkeypatch, url, expected):
    monkeypatch.setenv("LLM_GATEWAY_URL", url)
    assert provisioner._gateway_address() == expected


def test_spe_container_is_on_the_internal_network_only():
    client = MagicMock()
    client.networks.get.side_effect = provisioner.docker.errors.NotFound("none")
    client.containers.get.side_effect = lambda name: (
        MagicMock()
        if name == provisioner.POSTGRES_CONTAINER
        else (_ for _ in ()).throw(provisioner.docker.errors.NotFound("none"))
    )
    proxy = MagicMock()
    proxy.ports = {"8888/tcp": [{"HostPort": "40000"}]}
    client.containers.run.side_effect = [MagicMock(id="spe"), proxy]

    with patch.object(provisioner, "client", client), patch.object(provisioner, "log_event"):
        info = provisioner.provision("abcd-1234-efgh-5678", "user", "pw")

    assert client.networks.create.call_args.kwargs["internal"] is True
    spe_call, proxy_call = client.containers.run.call_args_list
    spe = spe_call.kwargs
    assert spe["network"] == "spe-net-abcd1234efgh"
    assert "ports" not in spe and "extra_hosts" not in spe
    assert spe["environment"]["LLM_GATEWAY_URL"] == "http://spe-proxy-abcd1234efgh:8006"

    forwards = egress_proxy.parse_forwards(proxy_call.kwargs["environment"]["FORWARDS"])
    assert [f[0] for f in forwards] == [8888, 8006]
    assert forwards[0][1:] == ("spe-abcd1234efgh", 8888)
    assert "DATABASE_URL" not in proxy_call.kwargs["environment"]
    assert info["host_port"] == 40000
