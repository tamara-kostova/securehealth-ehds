"""
Docker SPE provisioner.

Lifecycle per permit:
  provision() → creates internal network → connects Postgres → launches JupyterLab
                → launches the egress proxy
  teardown()  → stops both containers → disconnects Postgres → removes network

The internal Docker network is the EHDS no-egress control:
  docker network create --internal spe-net-<id>
The SPE container is attached to that network only, so it has NO route to the internet.
Verify inside the container:
  curl https://example.org  →  must fail (could not resolve host / network unreachable)

Two connections still have to cross that boundary: the researcher's browser reaching
JupyterLab, and the notebook reaching the LLM gateway. Both go through a second
container (egress_proxy.py) that sits on the internal network and on the default bridge
and forwards those two addresses and nothing else.
"""

import os
import secrets
from pathlib import Path
from urllib.parse import urlparse

import docker
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent.parent / ".env")

from apps.spe_provisioner import egress_proxy
from apps.spe_provisioner.projection import cdm_schema_name, results_schema_name
from shared.audit import log_event

client = docker.from_env()

SPE_IMAGE = os.getenv("SPE_IMAGE", "system-b-spe:latest")
POSTGRES_CONTAINER = os.getenv("POSTGRES_CONTAINER_NAME", "securehealth-ehds-postgres-1")
POSTGRES_INTERNAL_PORT = 5432
JUPYTER_PORT = 8888
GATEWAY_PROXY_PORT = 8006
PROXY_SOURCE = Path(egress_proxy.__file__).read_text()


def _names(permit_id: str) -> tuple[str, str, str]:
    """(network, SPE container, proxy container) names for a permit."""
    short = permit_id.replace("-", "")[:12]
    return f"spe-net-{short}", f"spe-{short}", f"spe-proxy-{short}"


def _gateway_address() -> str:
    """host:port of the LLM gateway as the proxy container reaches it."""
    url = urlparse(os.getenv("LLM_GATEWAY_URL", "http://host.docker.internal:8006"))
    host = url.hostname or "host.docker.internal"
    if host in ("localhost", "127.0.0.1", "::1"):
        # .env often has the address used on the host. Inside the proxy container that
        # would be the proxy itself, and it would forward to its own port for ever.
        host = "host.docker.internal"
    return f"{host}:{url.port or 80}"


def _remove_container(name: str) -> bool:
    try:
        client.containers.get(name).remove(force=True)
        return True
    except docker.errors.NotFound:
        return False


def provision(permit_id: str, db_user: str, db_password: str) -> dict:
    """
    Spin up a JupyterLab SPE for a granted permit.
    Returns metadata needed to connect the researcher to the notebook.
    """
    net_name, ctr_name, proxy_name = _names(permit_id)
    token = secrets.token_hex(20)

    # 1. Internal network — no internet egress
    try:
        old_net = client.networks.get(net_name)
        old_net.reload()
        # Disconnect every container still attached — not just Postgres
        for attrs in list(old_net.attrs.get("Containers", {}).values()):
            try:
                ctr = client.containers.get(attrs["Name"].lstrip("/"))
                old_net.disconnect(ctr, force=True)
            except (docker.errors.NotFound, docker.errors.APIError):
                pass
        old_net.remove()
    except docker.errors.NotFound:
        pass
    network = client.networks.create(net_name, driver="bridge", internal=True)

    # 2. Connect Postgres to the SPE network so the container can reach the DB
    pg = client.containers.get(POSTGRES_CONTAINER)
    network.connect(pg, aliases=["postgres"])

    # 3. DB connection string uses the alias "postgres" on the internal network
    db_url = f"postgresql://{db_user}:{db_password}@postgres:{POSTGRES_INTERNAL_PORT}/omop"

    # 4. Remove leftover containers if any exist from a previous failed attempt
    _remove_container(ctr_name)
    _remove_container(proxy_name)

    # 5. Launch JupyterLab on the internal network only: no published port, no route
    #    out. It reaches the DB through the alias "postgres" and the LLM gateway through
    #    the proxy.
    container = client.containers.run(
        SPE_IMAGE,
        name=ctr_name,
        detach=True,
        network=net_name,
        environment={
            "DATABASE_URL": db_url,
            "PERMIT_ID": permit_id,
            # Present for pseudonymized permits; OHDSI tools point at these schemas.
            "CDM_SCHEMA": cdm_schema_name(permit_id),
            "RESULTS_SCHEMA": results_schema_name(permit_id),
            "JUPYTER_TOKEN": token,
            "LLM_GATEWAY_URL": f"http://{proxy_name}:{GATEWAY_PROXY_PORT}",
        },
        labels={"permit_id": permit_id, "role": "spe"},
    )

    # 6. Launch the proxy on the default bridge, which publishes the Jupyter port on the
    #    host and can reach the gateway, then attach it to the internal network too.
    proxy = client.containers.run(
        SPE_IMAGE,
        name=proxy_name,
        detach=True,
        network="bridge",
        entrypoint=["python3", "-u", "-c", PROXY_SOURCE],
        environment={
            "FORWARDS": (
                f"{JUPYTER_PORT}={ctr_name}:{JUPYTER_PORT},"
                f"{GATEWAY_PROXY_PORT}={_gateway_address()}"
            )
        },
        # host.docker.internal doesn't auto-resolve on Linux Docker — add it explicitly
        extra_hosts={"host.docker.internal": "host-gateway"},
        ports={f"{JUPYTER_PORT}/tcp": None},  # OS picks a free host port
        mem_limit="128m",
        labels={"permit_id": permit_id, "role": "spe-proxy"},
    )
    network.connect(proxy)

    proxy.reload()
    host_port = proxy.ports[f"{JUPYTER_PORT}/tcp"][0]["HostPort"]

    log_event(
        "spe.started",
        actor="provisioner",
        resource_id=permit_id,
        details={
            "container": ctr_name,
            "proxy": proxy_name,
            "network": net_name,
            "host_port": host_port,
        },
    )

    return {
        "container_id": container.id,
        "container_name": ctr_name,
        "network_id": network.id,
        "network_name": net_name,
        "host_port": int(host_port),
        "jupyter_url": f"http://localhost:{host_port}?token={token}",
        "token": token,
    }


def teardown(permit_id: str):
    """Stop the SPE container and clean up the network."""
    net_name, ctr_name, proxy_name = _names(permit_id)

    # Stop and remove container
    try:
        ctr = client.containers.get(ctr_name)
        ctr.stop(timeout=10)
        ctr.remove()
        log_event(
            "spe.stopped",
            actor="provisioner",
            resource_id=permit_id,
            details={"container": ctr_name},
        )
    except docker.errors.NotFound:
        pass
    _remove_container(proxy_name)

    # Disconnect Postgres and remove network
    try:
        network = client.networks.get(net_name)
        try:
            pg = client.containers.get(POSTGRES_CONTAINER)
            network.disconnect(pg, force=True)
        except (docker.errors.NotFound, docker.errors.APIError):
            pass
        network.remove()
    except docker.errors.NotFound:
        pass


def get_status(permit_id: str) -> dict:
    _, ctr_name, proxy_name = _names(permit_id)
    try:
        ctr = client.containers.get(ctr_name)
        ctr.reload()
        # The Jupyter port is published by the proxy, not by the SPE container.
        try:
            port_bindings = client.containers.get(proxy_name).ports.get(f"{JUPYTER_PORT}/tcp")
        except docker.errors.NotFound:
            port_bindings = None
        host_port = port_bindings[0]["HostPort"] if port_bindings else None

        token = None
        for env in ctr.attrs.get("Config", {}).get("Env", []):
            if env.startswith("JUPYTER_TOKEN="):
                token = env.split("=", 1)[1]
                break

        jupyter_url = None
        if host_port:
            jupyter_url = f"http://localhost:{host_port}"
            if token:
                jupyter_url += f"?token={token}"

        return {
            "status": ctr.status,
            "host_port": host_port,
            "jupyter_url": jupyter_url,
        }
    except docker.errors.NotFound:
        return {"status": "not_found", "host_port": None, "jupyter_url": None}
