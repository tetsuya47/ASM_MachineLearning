# Interface dependency plan — Python 3.12 / Windows

Date: 2026-12-03. Status: **PROPOSED; installation NOT APPROVED / NOT RUN**.
This plan covers I (FastAPI), J (Streamlit) and M (MCP). It does not authorize
market/news access, data processing, deployment or production inference.

## Local evidence before changes

`pyproject.toml` requires Python `>=3.12,<3.13`, has no mandatory runtime
dependencies and already declares optional analysis/test/schema-tools/market-data
groups. Pydantic `>=2.7,<3` was already optional. Explicit checks found no
`uv.lock`, `poetry.lock`, `pdm.lock`, `Pipfile.lock`, `requirements.lock`,
`requirements.txt`, `requirements-dev.txt` or `pylock.toml`. This was not a
recursive repository scan.

The Python 3.12.10 environment has NumPy 2.5.4, pandas 3.1.1, HTTPX 0.29.0,
packaging 26.3 and pytest 9.2.0. FastAPI, Pydantic/pydantic-core, Starlette,
Uvicorn, Streamlit and the MCP SDK are absent. No installer or resolver was
run. Distribution metadata is not proof that an optional framework works.

## Proposed direct pins

| Package | Exact proposed version | Purpose and compatibility |
|---|---|---|
| FastAPI | 0.165.0 | Python >=3.11; requires Starlette >=1.6.0, Pydantic >=2.9 and AnyIO >=4.1. Actual ASGI adapter with typed Pydantic responses. |
| Pydantic | 2.14.4 | Python >=3.10; satisfies FastAPI and MCP v2. Requires pydantic-core ==2.50.5, typing-extensions >=4.16 and typing-inspection >=0.4.4. |
| Starlette | 1.10.0 | Python >=3.11; AnyIO >=4,<5. Satisfies FastAPI and MCP/SSE transport floors. |
| Uvicorn | 0.55.0 | Python >=3.11. Minimal server package; no `standard` extra, reload/watchers or dotenv extras. No server is started by tests or factories. |
| Streamlit | 1.68.0 | Python >=3.11; pandas >=1.5.3,<4 and NumPy >=1.25,<3 preserve compatibility with installed pandas 3.1.1/NumPy 2.5.4. |
| MCP Python SDK | 2.3.0 | Python >=3.10; requires Pydantic >=2.12, AnyIO >=4.9 on Python 3.12, Starlette >=0.27, Uvicorn >=0.31.1, SSE-Starlette >=3.0 and HTTPX2 >=2.10. Uses the actual v2 API. |

These direct pins are proposed as `api`, `dashboard` and `mcp` optional groups
in `pyproject.toml`. Existing core/analysis/provider declarations remain intact.
Declaring an extra does not install or approve it. The runtime dependency graph
is not yet a lock file.

## Shared/transitive constraints and operational reasons

- Pydantic 2.14.4 pins pydantic-core 2.50.5, so the compiled core must not be
  selected independently. Official metadata includes a cp312 Windows amd64 wheel.
- MCP 2.3.0 pins `mcp-types==2.3.0`. Its `httpx2` dependency is a distinct
  distribution from existing `httpx==0.29.0`; do not replace HTTPX implicitly.
  Verified candidate HTTPX2 2.17.0 requires httpcore2 2.17.0 and AnyIO >=4.10.
  The shared AnyIO intersection is therefore `>=4.10,<5` if that candidate is
  resolved. The final selected version must be recorded by the approved resolver.
- Verified SSE-Starlette 3.7.1 requires Starlette >=0.49.1 and AnyIO >=4.7;
  proposed Starlette 1.10.0 satisfies it. FastAPI also adds annotated-doc,
  typing-inspection and OpenTelemetry API; these are not invented project services.
- Streamlit adds UI/runtime dependencies including PyArrow/protobuf/Tornado.
  Official metadata includes a cp312 Windows amd64 PyArrow 26.0.1 wheel. This
  does not validate an installed binary environment or prove a full resolution.
- Starlette 1.10's TestClient uses HTTPX2. API tests instead use an actual
  in-process ASGI transport and must not assume the existing HTTPX TestClient
  integration is interchangeable. No sockets or live HTTP requests are needed.
- MCP v2 settings are a plain Pydantic model; official migration documentation
  states `.env`/`MCP_*` environment loading was removed. The old v1 FastMCP import
  and BaseSettings defaults are intentionally avoided.
- Streamlit launch/test configuration must set `secrets.files=[]`,
  `server.fileWatcherType="none"` and `browser.gatherUsageStats=false` before
  runtime startup. The app never accesses `st.secrets`. Do not launch from the
  repository with defaults that could watch protected folders or probe secrets.

## Approval and installation boundary

Recommended installation target: a **new, isolated Python 3.12 virtual
environment** at `E:\ASM_MachineLearning\.venv-interfaces`, only after Owner
approval and confirming that this exact target does not already exist. Keep the
current Python environment intact. Do not reuse/replace an existing environment.

After approval, install only the explicit proposed package pins and their
resolved dependencies, using the existing Python 3.12 distribution. Do not use
`pip install -e .` or build a repository archive: interface verification can use
the existing source paths without packaging or scanning the repository. Run the
installer from a safe empty temporary directory outside the repository. Do not
use dotenv files, credential config, private package indexes or provider extras.

Then record resolver output, run `pip check`, verify distribution versions and
produce an exact transitive environment inventory/lock from installed metadata.
No hand-written transitive lock is claimed now. Run the guarded offline unit,
contract and actual ASGI/Streamlit/MCP framework tests. No real transport, browser
server, crawler, model training pipeline or protected dataset is required.

Risks needing actual runtime evidence: future major Starlette/MCP interfaces,
compiled Windows wheels, Streamlit initialization side effects, transitive
resolution and compatibility of AppTest/ASGI SDK tooling with the test firewall.
An alternative is to retain the framework-independent source/tests and leave
framework execution pending; no framework shim or downgrade is substituted.

## Sources checked as dependency documentation only

- [FastAPI version metadata](https://pypi.org/pypi/fastapi/0.165.0/json) and
  [pinned dependency declarations](https://github.com/fastapi/fastapi/blob/0.165.0/pyproject.toml).
- [Pydantic version metadata](https://pypi.org/pypi/pydantic/2.14.4/json).
- [Starlette version metadata](https://pypi.org/pypi/starlette/1.10.0/json).
- [Uvicorn version metadata](https://pypi.org/pypi/uvicorn/0.55.0/json).
- [Streamlit version metadata](https://pypi.org/pypi/streamlit/1.68.0/json),
  [configuration reference](https://docs.streamlit.io/develop/api-reference/configuration/config.toml)
  and [pinned secrets implementation](https://github.com/streamlit/streamlit/blob/1.68.0/lib/streamlit/runtime/secrets.py).
- [MCP version metadata](https://pypi.org/pypi/mcp/2.3.0/json),
  [v2 migration](https://py.sdk.modelcontextprotocol.io/migration/),
  [pinned dependencies](https://github.com/modelcontextprotocol/python-sdk/blob/v2.3.0/pyproject.toml)
  and [server implementation](https://github.com/modelcontextprotocol/python-sdk/blob/v2.3.0/src/mcp/server/mcpserver/server.py).

Only public dependency metadata/documentation was inspected in memory. No
package artifact, market data, news data or credential was downloaded/read.

## Runtime-verification audit update — 2026-12-03

The historical metadata-only checkpoint above has been followed by actual pip
dry-runs. Both the original six pins and a full verification selection resolved
successfully on Windows CPython 3.12.10, exit 0. No package was installed and
environment creation still awaits the explicit Owner approval required by the
current runtime-verification request.

The full selection adds existing pytest/HTTPX/analysis versions for test
execution and freezes 64 resolved distributions with wheel hashes. It avoids
implicitly upgrading installed analysis versions or assuming MCP's HTTPX2
provides the HTTPX client used by ASGI tests. Review
[RUNTIME_VERIFICATION.md](RUNTIME_VERIFICATION.md) and
[the generated requirements](runtime_verification/resolved-requirements.txt)
for the exact approval target, compatibility evidence and runtime test limits.
