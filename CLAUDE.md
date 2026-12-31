# Claude Code Guidelines for Calendar Agent

## Project Overview

Calendar Agent is a FastAPI server that provides a privacy-focused interface between AI orchestrators and the Google Calendar API. The LLM endpoints process event content locally and return generated text; the list and search endpoints return `EventSummary` rows (metadata plus the organizer's and creator's email addresses, no description, no attendee list); the single-event detail routes (`.../events/{event_id}` and `/respond`) return the full Google event, description and attendee addresses included.

## Key Architecture Decisions

1. **Minimal Architecture**: Single-module design mirroring the email-agent pattern
2. **Stateless Operations**: No database; all state lives in the Google Calendar backend
3. **LLM Abstraction**: Provider interface allows swapping between local MLX and hosted APIs
4. **Privacy-First**: LLM processing of event content is local; list/search rows carry only metadata and the organizer/creator addresses (no description, no attendee list). The single-event detail routes return the full Google event -- keep that in mind before adding a route that fans a detail response out

## File Structure

- `calendar_agent/calendar_server.py` - Main FastAPI app with all endpoints
- `calendar_agent/auth.py` - Bearer-token settings and the check in front of the app
- `calendar_agent/proxy_client.py` - HTTP client for api-proxy server
- `calendar_agent/llm_service.py` - LLM provider abstraction
- `calendar_agent/calendar_utils.py` - Utility functions
- `calendar_agent/exceptions.py` - Custom exception classes

## Running the Server

```bash
uv run python -m calendar_agent.calendar_server
```

## Running Tests

```bash
uv run pytest                    # All tests
uv run pytest -v                 # Verbose output
uv run pytest --cov=calendar_agent  # With coverage
```

## Code Style

- Use ruff for linting and formatting
- Follow existing patterns in the codebase
- All async operations use httpx
- Response models follow success/error pattern

## Common Tasks

### Adding a New Endpoint

1. Define request/response Pydantic models in `calendar_server.py`
2. Add the endpoint function with FastAPI decorators
3. Add tests in `test_calendar_server.py`
4. Document in README.md (required by documentation tests)

### Authentication (issue #15)

- Every route but `/health` needs `Authorization: Bearer <token>`. The check
  is `BearerAuthMiddleware` in `calendar_agent/auth.py`, added once in
  `calendar_server.py` in front of the whole app. A new route is covered by
  doing nothing: do not add a per-route auth dependency, and do not move the
  check behind routing (it must stay ahead of validation and of the proxy's
  operator-approval wait)
- Keep `BearerAuthMiddleware` the outermost user middleware: `add_middleware`
  puts each new middleware in front of the earlier ones, and one in front of
  the check sees and can answer a request before its token is checked. Add
  any new middleware before the check's `add_middleware` call.
  `test_the_token_check_is_the_outermost_middleware` fails otherwise
- There is one list, `EXEMPT_PATHS`, and it lists exemptions.
  `tests/test_auth_routes.py::TestRequiredMode` walks `app.routes` and fails
  if any route other than `/health` answers a tokenless or wrong-token
  request with anything but 401, so growing the exempt list means changing
  that test on purpose
- `EXEMPT_PATHS` is compared with `scope["path"]` exactly. Keep it exact: a
  suffix match would also exempt a real route whose last path parameter is
  spelled `health` (`DELETE /calendars/health/events/health`), which
  `test_a_path_parameter_spelled_health_does_not_open_a_route` checks; a
  prefix match would exempt every path under `/health/`, which
  `test_a_path_or_method_the_app_does_not_have_is_refused_too` checks. The
  cost of exact matching: behind `uvicorn --root-path` the path includes the
  prefix, so `/health` needs a token there (it fails closed; the Dockerfile
  uses no root path). `test_under_a_root_path_health_needs_the_token` pins
  that
- Settings (`CALENDAR_AGENT_API_KEYS`, `CALENDAR_AGENT_AUTH`) are read in the
  start-up hook (`lifespan` -> `settings_at_startup`), not at import, and an
  unusable set raises `AuthConfigError` there so the server exits. Tests get
  theirs from the autouse `auth_settings` fixture in `tests/conftest.py`
  (`required`, one synthetic token) and the `client` fixtures send that
  token; a test of another mode assigns `app.state.auth_settings` (see
  `use_settings` in `tests/test_auth_routes.py`)
- A refusal is 401 with `WWW-Authenticate: Bearer` and
  `{"success": false, "error": "Missing or invalid bearer token"}`: the same
  body for a missing and a wrong token, and no `outcome` (nothing was
  attempted)
- Do not put a token, configured or presented, in a log line, an error
  message or a response. Settings errors name an entry by position and
  repeat nothing from the value (a token can be pasted into the name slot).
  `TestNoTokenTextAnywhere` and `TestMalformedApiKeys` pin this
- Log the route template (`route_template`), not `scope["path"]`: the path
  holds calendar and event ids and is caller-controlled text
- A script that calls this service reads its token from
  `CALENDAR_AGENT_API_KEY` and hands it to `curl` on stdin (`-H @-`), as
  `scripts/calendar-delete-event.sh` does
- The OpenAPI document gets the scheme from `declare_bearer_scheme`, because
  FastAPI does not document a middleware
- The app has only plain HTTP routes. The middleware also refuses a
  WebSocket handshake without a token (close code 1008; the exempt paths
  apply to HTTP only), and the route walk fails on any route that is not a
  plain HTTP route until it is taught how to call it

### Modifying LLM Behavior

- System prompts are in `llm_service.py`
- Always include security warnings about untrusted content
- Use THINKING_PATTERN regex to strip Qwen3 thinking tags

### Updating the api-proxy Contract Snapshot

- `docs/api-proxy-openapi-doc.json` is a stamped snapshot of the api-proxy
  OpenAPI spec (`x-generated-from` records source commit and time) — the
  authoritative spec is generated at runtime by the api-proxy FastAPI app
- `tests/test_proxy_contract.py` fails if `proxy_client.py` calls a route the
  snapshot doesn't contain; refresh the snapshot in the same change that adds
  the client method
- Refresh with `uv run python scripts/refresh_openapi.py --checkout <path>`
  (local api-proxy checkout) or `--url <proxy-url>` (running instance)

### Error Handling

- Use `ProxyAuthError` for 401 responses
- Use `ProxyForbiddenError` for 403 responses (policy blocks and operator
  rejections — the proxy blocks mutations in-line for human approval, so a
  403 means rejected, never "confirmation pending")
- Use `ProxyNotFoundError` for 404 responses (the calendar or event does not
  exist — the *expected* answer when verifying that a delete took effect, so
  it must not be folded into the generic upstream-error bucket)
- Use `ProxyTimeoutError` when the proxy doesn't answer before the client
  timeout (outcome unknown — the mutation may still complete if approved)
- Use its base class `ProxyOutcomeUnknownError` when the proxy answers a write
  with 502 and `error: "backend_outcome_unknown"` (issue #13): it may have
  reached Google, but no complete answer came back. The same goes for a write
  whose connection to the proxy breaks (`DROPPED_CONNECTION_ERRORS`, four
  httpx errors by name; a write that could not connect was not sent and stays
  `ProxyError`), and for a write whose answer arrived and cannot be read
  (issue #19): httpx could not decode it (`UNDECODABLE_ANSWER_ERRORS`; when
  the status of that answer, which a response hook in `_send` keeps, is a
  4xx, or a 5xx other than 502, the answer goes on to `_handle_response`
  under its status instead), or it
  is a 2xx whose body is not a JSON object (`_is_unreadable_success`; a 204
  to a delete has no body by design and is read as its claim of
  success). Catch the base class
  wherever `unknown` is decided. These checks are in `CalendarProxyClient._send`
  and skip GETs, so a new write method that uses `_send` is covered and a
  read is answered as before. A 502 with `backend_error`, with `error`
  missing or unrecognised, or with a body that is not JSON is a plain
  `ProxyError`, and `TooManyRedirects` is too.
  `tests/test_backend_outcome_unknown.py` pins this
- Use `ProxyRequestError` for any other 4xx (it carries the proxy's status
  and message; `error_status_code` passes 400 through and maps the rest to
  502 — 404/410 never reach it, they are `ProxyNotFoundError`)
- Use `RsvpCalendarRefusedError` when `POST .../respond` names a calendar
  that is not the authenticated user's own (`primary` or the account's own
  calendar id) — a local refusal: the RSVP is not forwarded;
  `error_status_code` maps it to 400. The check itself reads
  `GET /calendars/primary` once per process (cached) for a non-`primary` id;
  if that read fails, `require_own_calendar_for_rsvp` re-raises it as a plain
  `ProxyError` → 502 saying the ownership check could not be performed and
  nothing was sent — not 504 or 404, because no RSVP was attempted
- `ProxyServerError` is the `ProxyError` raised for a 5xx answer from the
  proxy. `create_event` reads the event back after one (see "The Event Id
  of a Create"); the other routes handle it as the `ProxyError` it is (502).
  A request that could not connect stays a plain `ProxyError`
- Use `ProxyError` for other proxy errors
- Use `LLMError` for LLM failures
- Always return the `{"success": false, "error": "..."}` envelope via
  `error_response(...)` so the HTTP status agrees with the body (issue #4):
  400 passed through from a proxy 400 (`ProxyRequestError`; e.g. `/respond`
  when the authenticated user is not an attendee) or a local RSVP calendar
  refusal (`RsvpCalendarRefusedError`), 403 forbidden/rejected,
  404 absent (`ProxyNotFoundError`), 409 on a create whose id is in use (see
  "The Event Id of a Create"), 504 outcome unknown, 502 upstream
  proxy/LLM failure (including a proxy 401 or any other proxy 4xx, or a
  delete the proxy claimed but the re-read contradicts), 500 unexpected —
  never 200 for a failure. Caller errors are 422 from request validation,
  raised *before* anything is sent upstream — e.g. `EventUpdateRequest` /
  `EventPatchRequest` refusing a body that would forward nothing
  (`_require_forwardable_payload`), which covers PUT, PATCH and bulk
  `updates` from one place
- 422s carry the same envelope: the `RequestValidationError` handler
  (`validation_error_envelope`) returns `{"success": false, "error":
  "<loc>: <msg>; ...", "detail": [...]}` — keep `detail`, callers read it
- Every mutation envelope carries an `outcome` (`OperationOutcome`):
  `succeeded` / `failed` / `unknown`, plus `not_attempted` for bulk items —
  except a request-validation 422, which carries the validation envelope
  above instead (nothing was attempted, so there is no outcome to report;
  `TestValidation422CarriesNoOutcome` pins this).
  Never collapse `unknown` into `failed`: a timed-out mutation may still be
  applied when the operator approves it (treating that as failure is what
  produced the duplicate-event incident in issue #4), and one whose answer
  was lost on the way back may already have been applied (issue #13)
- **Deletes are verified server-side** (`verified_delete`): the proxy's
  answer is a claim; the re-read (`event_presence`: gone / present /
  inconclusive) decides. 200 only after the event is observed gone; a
  success claim with the event still present is 502/`failed`; a timeout, a
  lost answer or an answer that could not be read (`ProxyOutcomeUnknownError`)
  with it still present is 504/`unknown`; an
  unreadable re-read is 504/`unknown`.
  403 and 404 from the delete are definitive and skip the re-read
- `/bulk-actions` status is `bulk_status_code(codes)`, ranked by
  `BULK_STATUS_PRECEDENCE` (504 > 403 > 502 > 500 > 404) — never by position.
  The envelope `error` is always set when any item did not succeed
  (`bulk_error_summary`). After the first `unknown` outcome the loop stops
  and the remaining items are `not_attempted` (the operator is not
  answering, or the answer was lost or could not be read; each further
  gated call could hold
  the connection another full `CONFIRM_TIMEOUT`, queue another approval, or
  end `unknown` too)
- Mutations use `CONFIRM_TIMEOUT` (env `PROXY_CONFIRM_TIMEOUT`, default
  window + 30s = 330s; `resolve_confirm_timeout` refuses `nan`/`inf` and any
  value below `PROXY_CONFIRMATION_WINDOW + CONFIRM_TIMEOUT_MARGIN`); reads
  use `READ_TIMEOUT`
- `PROXY_CONFIRMATION_WINDOW` (env, default 300s) is a *copy* of api-proxy's
  `--confirmation-timeout`, which the proxy does not expose on `/health`. The
  guard is honest only while the two are kept in step by hand; changing one
  without the other re-creates issue #4 silently. Refuses `<= 0` (the proxy
  reads that as "wait forever", which nothing can outlive)

### The Event Id of a Create (issue #18)

- `create_event` sends the create with an `id`: the caller's `event_id`
  query parameter, or `new_event_id()` (a version 4 UUID as hex; random, with
  nothing from the event in it, because Google does not promise to notice a
  reused id). The answer (`EventCreateResponse`) names it as
  `requested_event_id`. `EVENT_ID_RULE` in `calendar_utils.py` is a copy of
  Google's rule for caller-chosen ids, which api-proxy enforces too from its
  pull request #41 on (422; an older one ignores the field)
- **Sending the id proves nothing.** api-proxy passes it to Google from its
  pull request #41 on; an older one answers 200 and drops it. So
  `event_id_state` (`EventIdState`) is set from evidence: `created` when the
  event that came back carries the id, `not_used` when a successful create
  came back under another id. Do not report `created`, and do not put an
  event in `event`, on the strength of the id having been sent
- After a create whose answer was lost or unreadable
  (`ProxyOutcomeUnknownError`), was a 5xx (`ProxyServerError`) or was a 409
  (`ProxyRequestError` with that status: the id is in use, possibly by a
  deleted event), the route reads the event once by the id
  (`read_event_by_requested_id`). That returns `EXISTS` or `DELETED` when the
  read shows an event carrying the id with a status Google documents, and
  `UNCONFIRMED` for everything else (with a sentence saying whether the read
  answered not found or failed, which only chooses words in a 409 or 504
  error). `UNCONFIRMED` after a lost answer or a
  5xx leaves the answer as it was (504 or 502): not finding the event is not
  evidence that the create failed, because it may still be approved and a
  proxy that drops ids has the event under another id. Do not turn it into
  `failed`
- A live event found under an id chosen in this request is this create's:
  200, `created`, one entry in `warnings`. Under an id the caller named it
  may be an earlier send's, so the status stays (409, 504 or 502), the state
  is `exists` and the event goes in `existing_event`, not in `event`
- A 409 under an id chosen in this request whose read shows neither the
  event nor a cancelled one is answered 504 with an `Outcome unknown:`
  error (review of pull request #22): the id was sent once, so, where the
  proxy passes ids on, the event this create made very probably holds it
  (behind a proxy that drops ids nothing is under the id, and an event this
  create made would be under another; the error text says both), and callers
  read a 4xx as "not made". Under an id the caller named the same proxy
  answer stays a 409, whose text says something may hold the id
- The 409 and that 504 are returned by the route itself; `error_status_code`
  still maps a proxy 409 on the other writes to 502
- An `id` in the request body stays in `GOOGLE_READ_ONLY_EVENT_FIELDS` and is
  dropped: a fetched event posted back as a create must make a new event
- The answer has no top-level `id` or `event_id`: the workspace's create
  wrapper prints the answer's own `id` as the event's id when `event` is
  null
- `tests/test_create_event_id.py` holds this against a stand-in for both
  kinds of proxy (`StandInProxy(passes_ids=...)`); its
  `test_what_every_answer_to_a_create_keeps_to` runs a grid of proxy answers
  and checks the rules above on each

### Wrapper Scripts

- `scripts/calendar-delete-event.sh` is the supported way to delete an event
  from a script. It re-reads the event to decide, and exits `0` success /
  `1` failure / `2` unknown / `3` not found (the DELETE itself 404/410'd with
  calendar-agent's envelope — the id never existed, nothing was deleted) /
  `4` usage or configuration error (nothing attempted). Exit `2` means do
  not act — never create a replacement event until a deletion has been
  observed complete
- Its DELETE deadline (`CALENDAR_DELETE_MAX_TIME`, default 340) must exceed
  calendar-agent's mutation budget (`CALENDAR_AGENT_CONFIRM_TIMEOUT`,
  default 330, a hand-kept copy of the server's `PROXY_CONFIRM_TIMEOUT`);
  it refuses to run otherwise. The verify GET has its own 35s deadline.
  Worst case 375s: callers must pass a tool timeout above that
- Any `5xx` from the DELETE is `unknown`, not `failed` — a 502 can be a
  transport fault after the request reached the proxy's approval queue. A
  404 counts as "absent" only when the body carries the `success` envelope;
  a bare router 404 (wrong `CALENDAR_AGENT_URL`) is inconclusive
- **The workspace's whitelisted copy and the `calendar-delete-event` skill
  are separate and unchanged by this repo** — both must be replaced after
  merge for any of this to take effect
- It is covered end to end by `tests/test_delete_event_script.py`, which runs
  the real script against a loopback stub of calendar-agent

### Request Validation (issue #8)

- Every request body model extends `StrictRequestModel` (`extra="forbid"`),
  nested ones included; `tests/test_calendar_server.py::TestRequestModelsAreStrict`
  walks the routes and fails on any model that doesn't, or on any request
  field typed as a bare `dict` (that would forward unknown keys verbatim)
- Undeclared query-string keys are a 422 too, via the app-level
  `reject_unknown_query_params` dependency; the allowed set is the route's
  own declared parameters, so nothing to maintain when adding one
- Event write bodies (create / PUT / PATCH / bulk `updates`) share
  `EventFields`; add a new Google event field there, once. Google's
  server-populated read-only keys are stripped by the named
  `GOOGLE_READ_ONLY_EVENT_FIELDS` set so fetched events round-trip — keep
  that set and the README list in sync
- `/search` accepts filter keys flat or nested; the fold derives its
  allowlist from `SearchFilters.model_fields`, so the fold itself needs no
  edit when a filter field is added. Adding one still means: forward it in
  `search_events` (and the proxy client), give
  `test_every_search_filter_field_is_accepted_flat` a sample value (and a
  proxy-key entry if the proxy's name differs), and list it in the README
  `/search` section. That test derives field *names* from `model_fields`,
  not values, so a new field fails it until it is forwarded and given a value
- Document every accepted field in README.md — the strict models make the
  README the contract callers must match

## Testing Guidelines

- Mock `get_calendar_client()` and `get_llm_service()` in tests
- Use `subtests` for documentation verification tests
- Test both success and error paths
- Sample data and event factories are in `tests/factories.py` (fixtures in `tests/conftest.py`)

## Dependencies

Production:
- fastapi, uvicorn - Web framework
- httpx - Async HTTP client
- pydantic - Data validation
- python-dotenv - Environment variables

Development:
- pytest, pytest-asyncio - Testing
- pytest-subtests - Documentation tests
- ruff - Linting and formatting
