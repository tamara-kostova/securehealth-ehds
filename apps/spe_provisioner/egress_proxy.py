"""
The only way in and out of an SPE container: a fixed list of TCP forwards.

The SPE container is attached to its internal Docker network and to nothing else, so it
has no route to the internet. This program runs in a second container that is attached
to both that network and the default bridge, and forwards exactly two connections:

  host port (published)  ->  JupyterLab in the SPE     (the researcher's browser)
  port 8006              ->  the LLM gateway            (ask_assistant / run_assistant)

It holds no data and no database credentials, and it forwards to the addresses in
FORWARDS only, so code in the SPE cannot use it to reach any other host.

Standard library only: the provisioner passes this file's source to `python -c` in a
container of the SPE image, so it needs no image of its own.

FORWARDS is "listen_port=host:port,listen_port=host:port".
"""

import asyncio
import os
from functools import partial


def parse_forwards(spec: str) -> list[tuple[int, str, int]]:
    """[(listen_port, target_host, target_port)] from "8888=spe-abc:8888,8006=host:8006"."""
    forwards = []
    for item in filter(None, (part.strip() for part in spec.split(","))):
        listen, _, target = item.partition("=")
        host, _, port = target.rpartition(":")
        if not (listen.isdigit() and host and port.isdigit()):
            raise ValueError(f"bad forward: {item!r}")
        forwards.append((int(listen), host, int(port)))
    return forwards


async def _pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
    except (ConnectionError, asyncio.CancelledError):
        pass
    finally:
        writer.close()


async def _forward(host: str, port: int, reader, writer) -> None:
    try:
        upstream_reader, upstream_writer = await asyncio.open_connection(host, port)
    except OSError:
        writer.close()
        return
    await asyncio.gather(_pipe(reader, upstream_writer), _pipe(upstream_reader, writer))


async def serve(forwards: list[tuple[int, str, int]]) -> None:
    servers = [
        await asyncio.start_server(partial(_forward, host, port), "0.0.0.0", listen)
        for listen, host, port in forwards
    ]
    await asyncio.gather(*(server.serve_forever() for server in servers))


if __name__ == "__main__":
    asyncio.run(serve(parse_forwards(os.environ["FORWARDS"])))
