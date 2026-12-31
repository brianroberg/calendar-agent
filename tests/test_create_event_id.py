"""calendar-agent chooses the event id before a create (issue #18).

Until now the id of a new event was Google's to choose and was known only
from the answer, so a create whose answer was lost left nothing to look up,
and a retry made a second event. The create route now sends an id of its
own choosing (or one the caller names with ``?event_id=``) and names it in
every answer.

Two proxies are in use while this is rolled out, and the route has to be
right against both: api-proxy from its pull request #41 on passes the id to
Google; an older one answers 200 and drops it without a word, and the only
sign is that the event comes back under another id.

These tests run the real route and the real proxy client. ``StandInProxy``
replaces the HTTP transport and plays api-proxy and Google together, in
either of the two behaviours. Nothing is sent anywhere else.
"""

import functools
import itertools
import json
import re
import uuid

import httpx
import pytest

from calendar_agent import calendar_server
from calendar_agent.proxy_client import CalendarProxyClient

# Google's rule for an id the caller chooses (events.insert, ``id``), as
# api-proxy enforces it: base32hex characters, 5 to 1024 of them.
GOOGLE_ID_RULE = re.compile(r"[0-9a-v]{5,1024}")

EVENTS_PATH = "/calendars/primary/events"
BODY = {
    "summary": "Planning (made up)",
    "start": {"dateTime": "2031-03-04T14:00:00Z"},
    "end": {"dateTime": "2031-03-04T15:00:00Z"},
}
DETAIL_KEYS = {"success", "event", "error", "warnings"}
CREATE_KEYS = DETAIL_KEYS | {"requested_event_id", "event_id_state", "existing_event"}

# What api-proxy answers when Google refuses an insert whose id is in use
# (api-proxy README, "409"; Google's error guide, "The requested identifier
# already exists").
ID_IN_USE = {
    "error": "backend_error",
    "message": "The requested identifier already exists.",
    "details": {
        "error": {
            "errors": [
                {
                    "domain": "global",
                    "reason": "duplicate",
                    "message": "The requested identifier already exists.",
                }
            ],
            "code": 409,
            "message": "The requested identifier already exists.",
        }
    },
}
NOT_FOUND = {"error": "backend_error", "message": "Not Found"}
REJECTED = {"error": "forbidden", "message": "Request rejected by operator"}
OUTCOME_UNKNOWN = {
    "error": "backend_outcome_unknown",
    "message": (
        "No complete response from upstream calendar.example (ReadTimeout); the "
        "request may have reached it, so its outcome is unknown"
    ),
}
GOOGLE_FAILED = {
    "error": "backend_error",
    "message": "Backend Error",
    "details": {"error": {"code": 500, "message": "Backend Error"}},
}


class StandInProxy:
    """api-proxy and Google together, for the creates and reads of one calendar.

    ``passes_ids`` chooses the proxy: True is api-proxy from pull request #41
    on, which sends a create's ``id`` to Google; False is an older one, which
    drops it, so Google chooses.

    A create is carried out unless ``create_applies`` is False, and answered
    truthfully unless ``create_answer`` says otherwise: an httpx error class
    to raise, or (status, content) to send. ``read_answer`` does the same for
    reads.
    """

    def __init__(self, passes_ids: bool):
        self.passes_ids = passes_ids
        self.events: dict[str, dict] = {}
        self.requests: list[tuple[str, str, dict | None]] = []
        self.create_applies = True
        self.create_answer: tuple[int, object] | type[httpx.HTTPError] | None = None
        self.read_answer: tuple[int, object] | type[httpx.HTTPError] | None = None
        self._google_ids = (f"googlechosen{n:03d}" for n in itertools.count(1))

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        self.requests.append((request.method, request.url.path, body))
        if request.method == "GET":
            answer = self._read(request.url.path.rsplit("/", 1)[1])
            forced = self.read_answer
        else:
            answer = self._create(body)
            forced = self.create_answer
        if forced is not None:
            answer = forced
        if isinstance(answer, type):
            raise answer("made-up transport failure")
        status, content = answer
        if isinstance(content, bytes):
            return httpx.Response(status, content=content)
        return httpx.Response(status, content=json.dumps(content))

    def _create(self, body: dict) -> tuple[int, object] | None:
        sent_id = body.get("id") if self.passes_ids else None
        if sent_id is not None and sent_id in self.events:
            return 409, ID_IN_USE
        if not self.create_applies:
            return None
        event_id = sent_id or next(self._google_ids)
        event = {k: v for k, v in body.items() if k != "id"}
        event |= {"id": event_id, "status": "confirmed", "kind": "calendar#event"}
        self.events[event_id] = event
        return 200, event

    def _read(self, event_id: str) -> tuple[int, object]:
        if event_id in self.events:
            return 200, self.events[event_id]
        return 404, NOT_FOUND

    def delete(self, event_id: str) -> None:
        """What Google keeps of a deleted event: readable by id, cancelled."""
        self.events[event_id] = self.events[event_id] | {"status": "cancelled"}

    @property
    def methods(self) -> list[str]:
        return [method for method, _, _ in self.requests]

    @property
    def sent_ids(self) -> list[str | None]:
        return [body.get("id") for method, _, body in self.requests if method == "POST"]


def install(monkeypatch, proxy: StandInProxy) -> StandInProxy:
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        functools.partial(httpx.AsyncClient, transport=httpx.MockTransport(proxy)),
    )
    monkeypatch.setattr(
        calendar_server,
        "get_calendar_client",
        lambda: CalendarProxyClient(proxy_url="http://proxy.invalid", api_key="k"),
    )
    return proxy


@pytest.fixture
def proxy(monkeypatch):
    """api-proxy from pull request #41 on: the id reaches Google."""
    return install(monkeypatch, StandInProxy(passes_ids=True))


@pytest.fixture
def older_proxy(monkeypatch):
    """Today's api-proxy: answers 200 and drops the id."""
    return install(monkeypatch, StandInProxy(passes_ids=False))


def create(client, **params) -> httpx.Response:
    return client.post(EVENTS_PATH, json=BODY, params=params or None)


class TestTheServerChoosesAnId:
    def test_a_create_sends_an_id_that_follows_googles_rule(self, client_no_mocks, proxy):
        create(client_no_mocks)
        (sent_id,) = proxy.sent_ids
        assert isinstance(sent_id, str)
        assert GOOGLE_ID_RULE.fullmatch(sent_id)

    def test_the_rest_of_the_body_is_sent_as_before(self, client_no_mocks, proxy):
        create(client_no_mocks)
        ((method, path, body),) = proxy.requests
        assert (method, path) == ("POST", "/calendar/v3/calendars/primary/events")
        assert {k: v for k, v in body.items() if k != "id"} == BODY

    def test_the_id_is_a_random_uuid(self, client_no_mocks, proxy):
        """Version 4, which is made of random bits; version 1 is made from
        the host's address and the clock (review of pull request #22,
        item 7)."""
        for _ in range(5):
            create(client_no_mocks)
        for sent_id in proxy.sent_ids:
            assert len(sent_id) == 32
            parsed = uuid.UUID(hex=sent_id)
            assert parsed.version == 4
            assert parsed.variant == uuid.RFC_4122

    def test_each_create_gets_its_own_id(self, client_no_mocks, proxy):
        for _ in range(20):
            create(client_no_mocks)
        assert len(set(proxy.sent_ids)) == 20

    def test_the_id_does_not_come_from_the_events_content(self, client_no_mocks, proxy):
        """Two creates of the same event get different ids: an id derived
        from the content would be refused the second time, and after the
        first event was deleted too."""
        first = create(client_no_mocks).json()
        second = create(client_no_mocks).json()
        assert first["success"] and second["success"]
        assert first["event"]["id"] != second["event"]["id"]
        assert len(proxy.events) == 2

    def test_an_id_in_the_body_is_still_dropped(self, client_no_mocks, proxy):
        """A fetched event posted back as a create carries the old event's
        id; that must go on making a new event, not ask for the same id."""
        response = client_no_mocks.post(EVENTS_PATH, json=BODY | {"id": "fetchedevent001"})
        assert response.status_code == 200
        (sent_id,) = proxy.sent_ids
        assert sent_id != "fetchedevent001"
        assert response.json()["requested_event_id"] == sent_id


class TestTheAnswerNamesTheId:
    def test_created_under_the_id(self, client_no_mocks, proxy):
        response = create(client_no_mocks)
        assert response.status_code == 200
        data = response.json()
        assert set(data) == CREATE_KEYS
        (sent_id,) = proxy.sent_ids
        assert data["success"] is True
        assert data["requested_event_id"] == sent_id
        assert data["event"]["id"] == sent_id
        assert data["event_id_state"] == "created"
        assert data["existing_event"] is None
        assert data["error"] is None
        assert data["warnings"] == []
        assert proxy.methods == ["POST"]

    @pytest.mark.parametrize(
        "answer",
        [
            pytest.param((403, REJECTED), id="rejected"),
            pytest.param((400, {"error": "proxy_error", "message": "Invalid calendarId"}), id="400"),
            pytest.param((401, {"error": "auth_error", "message": "Invalid API key"}), id="401"),
            pytest.param((404, NOT_FOUND), id="404"),
            pytest.param((422, {"error": "proxy_error", "message": "bad id"}), id="422"),
            pytest.param((429, {"error": "proxy_error", "message": "slow down"}), id="429"),
            pytest.param(httpx.ConnectError, id="could-not-connect"),
        ],
    )
    @pytest.mark.parametrize("named_by_caller", [False, True])
    def test_a_refused_create_names_the_id_and_claims_nothing_for_it(
        self, client_no_mocks, proxy, answer, named_by_caller
    ):
        """The same under an id the caller named, where an event is already
        under the id: no read is made, so it is not shown (review of pull
        request #22, item 9)."""
        if named_by_caller:
            proxy.events["0a1v9"] = {"id": "0a1v9", "status": "confirmed", "summary": "Older"}
        proxy.create_applies = False
        proxy.create_answer = answer
        response = create(client_no_mocks, **({"event_id": "0a1v9"} if named_by_caller else {}))
        assert response.status_code in (400, 403, 404, 502)
        data = response.json()
        assert set(data) == CREATE_KEYS
        assert data["success"] is False
        assert data["event"] is None
        assert data["requested_event_id"] == proxy.sent_ids[0]
        assert data["event_id_state"] == "unconfirmed"
        assert data["existing_event"] is None
        # Nothing was created and nothing suggests otherwise, so no read follows.
        assert proxy.methods == ["POST"]

    def test_the_answer_has_no_top_level_id(self, client_no_mocks, proxy):
        """The workspace's create wrapper prints ``event id:`` from the
        answer's own ``id`` when ``event`` is null. A top-level ``id`` on a
        failed create would be printed as the id of an event."""
        proxy.create_applies = False
        proxy.create_answer = (403, REJECTED)
        data = create(client_no_mocks).json()
        assert "id" not in data
        assert "event_id" not in data


class TestAnOlderProxyThatDropsTheId:
    """Deployed against today's api-proxy, a create must work as it does now
    and must not pass the id off as the event's."""

    def test_the_create_succeeds_and_the_id_is_reported_as_not_used(
        self, client_no_mocks, older_proxy
    ):
        response = create(client_no_mocks)
        assert response.status_code == 200
        data = response.json()
        assert set(data) == CREATE_KEYS
        assert data["success"] is True
        assert data["error"] is None
        assert data["warnings"] == []
        # The event is the one Google made, under the id Google chose.
        assert data["event"]["id"] == "googlechosen001"
        assert data["event"] == older_proxy.events["googlechosen001"]
        # The id this server asked for names nothing, and the answer says so.
        assert data["requested_event_id"] == older_proxy.sent_ids[0]
        assert data["requested_event_id"] != data["event"]["id"]
        assert data["event_id_state"] == "not_used"
        assert data["existing_event"] is None
        assert older_proxy.methods == ["POST"]
        assert len(older_proxy.events) == 1

    @pytest.mark.parametrize(
        "event",
        [
            pytest.param({"status": "confirmed", "summary": "no id at all"}, id="no-id"),
            pytest.param({"id": None, "status": "confirmed"}, id="null-id"),
            pytest.param({"id": 12345, "status": "confirmed"}, id="id-not-text"),
            pytest.param({}, id="empty-object"),
        ],
    )
    def test_an_event_that_does_not_show_the_id_is_not_taken_to_have_it(
        self, client_no_mocks, proxy, event
    ):
        proxy.create_answer = (200, event)
        data = create(client_no_mocks).json()
        assert data["success"] is True
        assert data["event"] == event
        assert data["event_id_state"] == "not_used"


@pytest.mark.parametrize(
    "method,path,body",
    [
        ("GET", f"{EVENTS_PATH}/e1", None),
        ("PUT", f"{EVENTS_PATH}/e1", BODY),
        ("PATCH", f"{EVENTS_PATH}/e1", {"summary": "Renamed"}),
        ("POST", f"{EVENTS_PATH}/e1/respond", {"response_status": "accepted"}),
    ],
)
def test_the_other_event_answers_gain_no_field(client, mock_proxy_client, method, path, body):
    response = client.request(method, path, json=body)
    assert response.status_code == 200
    assert set(response.json()) == DETAIL_KEYS


GOOD_IDS = [
    pytest.param("0a1v9", id="five-characters"),
    pytest.param("v" * 1024, id="1024-characters"),
    pytest.param("0123456789abcdefghijklmnopqrstuv", id="the-whole-alphabet"),
]
BAD_IDS = [
    pytest.param("", id="empty"),
    pytest.param("0a1v", id="four-characters"),
    pytest.param("v" * 1025, id="1025-characters"),
    pytest.param("0a1vw", id="the-letter-w"),
    pytest.param("0a1vz", id="the-letter-z"),
    pytest.param("0A1V9", id="upper-case"),
    pytest.param("0a1v9\n", id="newline-after"),
    pytest.param("\n0a1v9", id="newline-before"),
    pytest.param("0a1 v9", id="space"),
    pytest.param("0a1v9_20310304", id="underscore"),
    pytest.param("0a1-v9", id="hyphen"),
    pytest.param("０a1v9", id="full-width-digit"),
]


class TestTheCallerNamesTheId:
    """``?event_id=`` repeats a create under the id an earlier answer named."""

    @pytest.mark.parametrize("event_id", GOOD_IDS)
    def test_a_well_formed_id_is_the_one_sent(self, client_no_mocks, proxy, event_id):
        response = create(client_no_mocks, event_id=event_id)
        assert response.status_code == 200
        assert proxy.sent_ids == [event_id]
        data = response.json()
        assert data["requested_event_id"] == event_id
        assert data["event"]["id"] == event_id
        assert data["event_id_state"] == "created"

    @pytest.mark.parametrize("event_id", BAD_IDS)
    def test_a_malformed_id_is_a_422_and_nothing_is_sent(
        self, client_no_mocks, proxy, event_id
    ):
        response = create(client_no_mocks, event_id=event_id)
        assert response.status_code == 422
        data = response.json()
        assert data["success"] is False
        assert data["detail"][0]["loc"] == ["query", "event_id"]
        assert "5 to 1024" in data["error"]
        assert proxy.requests == []

    def test_against_an_older_proxy_the_callers_id_is_reported_as_not_used(
        self, client_no_mocks, older_proxy
    ):
        response = create(client_no_mocks, event_id="0a1v9")
        assert response.status_code == 200
        data = response.json()
        assert older_proxy.sent_ids == ["0a1v9"]
        assert data["requested_event_id"] == "0a1v9"
        assert data["event"]["id"] == "googlechosen001"
        assert data["event_id_state"] == "not_used"

    @pytest.mark.parametrize(
        "method,path,body",
        [
            ("PUT", f"{EVENTS_PATH}/e1", BODY),
            ("PATCH", f"{EVENTS_PATH}/e1", {"summary": "Renamed"}),
            ("DELETE", f"{EVENTS_PATH}/e1", None),
            ("POST", f"{EVENTS_PATH}/e1/respond", {"response_status": "accepted"}),
        ],
    )
    def test_no_other_write_takes_the_parameter(
        self, client, mock_proxy_client, method, path, body
    ):
        response = client.request(method, path, json=body, params={"event_id": "0a1v9"})
        assert response.status_code == 422
        assert response.json()["detail"][0]["loc"] == ["query", "event_id"]


# Answers to a create that leave it unknown whether the event was made (504).
LOST_ANSWERS = [
    pytest.param(httpx.ReadError, id="connection-dropped"),
    pytest.param(httpx.ReadTimeout, id="timed-out"),
    pytest.param((502, OUTCOME_UNKNOWN), id="backend-outcome-unknown"),
    pytest.param(httpx.DecodingError, id="undecodable"),
    pytest.param((200, b"OK"), id="2xx-not-json"),
]
# A 5xx answer: reported as failed (502), though Google can have made the
# event before it failed.
SERVER_ERRORS = [
    pytest.param((500, GOOGLE_FAILED), id="google-500"),
    pytest.param((503, GOOGLE_FAILED), id="google-503"),
    pytest.param(
        (502, {"error": "backend_error", "message": "the request was not sent"}),
        id="proxy-502",
    ),
]
NO_ANSWER = LOST_ANSWERS + SERVER_ERRORS
# Reads that do not show an event with the id.
UNREADABLE_READS = [
    pytest.param(httpx.ReadTimeout, id="timed-out"),
    pytest.param(httpx.ConnectError, id="could-not-connect"),
    pytest.param((502, OUTCOME_UNKNOWN), id="502"),
    pytest.param((500, GOOGLE_FAILED), id="500"),
    pytest.param((403, REJECTED), id="403"),
    pytest.param((200, b"OK"), id="not-json"),
    pytest.param((200, []), id="json-list"),
    pytest.param((200, None), id="json-null"),
    pytest.param((200, {"id": "someoneelse01", "status": "confirmed"}), id="another-id"),
    pytest.param((200, {"status": "confirmed"}), id="no-id"),
    # A deleted event that is not the one asked for says nothing about the
    # id either (review of pull request #22, item 8).
    pytest.param((200, {"id": "someoneelse01", "status": "cancelled"}), id="deleted-another-id"),
    pytest.param((200, {"status": "cancelled"}), id="deleted-no-id"),
    pytest.param((200, {"id": "0a1v9"}), id="no-status"),
    pytest.param((200, {"id": "0a1v9", "status": None}), id="null-status"),
    pytest.param((200, {"id": "0a1v9", "status": 7}), id="status-not-text"),
    pytest.param((200, {"id": "0a1v9", "status": "somethingnew"}), id="status-not-googles"),
    pytest.param((200, {"id": "0a1v9", "status": []}), id="status-a-list"),
]


def expected_status(answer) -> int:
    return 502 if answer in [p.values[0] for p in SERVER_ERRORS] else 504


def error_of_an_update(client, proxy) -> str:
    """The ``error`` an update gets for the answer the stand-in is set to
    give: the sentence a create got for it before this change."""
    response = client.put(f"{EVENTS_PATH}/e1", json=BODY)
    return response.json()["error"]


class TestAfterNoUsableAnswerTheEventIsReadByItsId:
    """The create went out under an id of this server's choosing, so an event
    read back under that id is the one this create made."""

    @pytest.mark.parametrize("answer", NO_ANSWER)
    def test_found_it_is_reported_as_created(self, client_no_mocks, proxy, answer):
        proxy.create_answer = answer
        response = create(client_no_mocks)
        (sent_id,) = proxy.sent_ids
        assert proxy.methods == ["POST", "GET"]
        assert proxy.requests[1][1] == f"/calendar/v3/calendars/primary/events/{sent_id}"
        assert response.status_code == 200
        data = response.json()
        assert set(data) == CREATE_KEYS
        assert data["success"] is True
        assert data["error"] is None
        assert data["event"] == proxy.events[sent_id]
        assert data["event"]["id"] == data["requested_event_id"] == sent_id
        assert data["event_id_state"] == "created"
        assert data["existing_event"] is None
        (warning,) = data["warnings"]
        assert "read back" in warning
        assert len(proxy.events) == 1
        # The warning quotes what the answer would otherwise have said, so a
        # caller can see why this success came by a read (review of pull
        # request #22, item 12).
        assert warning == (
            "The proxy's answer to this create did not confirm it "
            f"({error_of_an_update(client_no_mocks, proxy)}). The event was read "
            "back under the id this server chose for it, so it was created."
        )

    @pytest.mark.parametrize("answer", NO_ANSWER)
    def test_not_found_the_answer_is_what_it_was(self, client_no_mocks, proxy, answer):
        """Not finding it proves nothing: the create may yet be approved, or
        the proxy may have dropped the id. The answer stays as it was."""
        proxy.create_applies = False
        proxy.create_answer = answer
        response = create(client_no_mocks)
        assert proxy.methods == ["POST", "GET"]
        assert response.status_code == expected_status(answer)
        data = response.json()
        assert set(data) == CREATE_KEYS
        assert data["success"] is False
        assert data["event"] is None
        assert data["requested_event_id"] == proxy.sent_ids[0]
        assert data["event_id_state"] == "unconfirmed"
        assert data["existing_event"] is None
        assert data["warnings"] == []
        assert data["error"] == error_of_an_update(client_no_mocks, proxy)

    @pytest.mark.parametrize("read", UNREADABLE_READS)
    @pytest.mark.parametrize("answer", [httpx.ReadError, (500, GOOGLE_FAILED)])
    def test_a_read_that_does_not_show_the_event_changes_nothing(
        self, client_no_mocks, proxy, answer, read
    ):
        """The event is there, but the read does not show an event with the
        id and a status, so nothing is claimed."""
        proxy.create_answer = answer
        proxy.read_answer = read
        response = create(client_no_mocks, event_id="0a1v9")
        assert proxy.methods == ["POST", "GET"]
        assert response.status_code == expected_status(answer)
        data = response.json()
        assert data["success"] is False
        assert data["event"] is None
        assert data["event_id_state"] == "unconfirmed"
        assert data["existing_event"] is None
        assert data["error"] == error_of_an_update(client_no_mocks, proxy)

    @pytest.mark.parametrize("answer", NO_ANSWER)
    def test_the_create_itself_is_sent_once(self, client_no_mocks, proxy, answer):
        proxy.create_answer = answer
        create(client_no_mocks)
        assert proxy.methods.count("POST") == 1


# A calendar that is not the literal "primary" (made up).
OTHER_CALENDAR = "made-up-team@group.calendar.example"


class TestTheReadGoesToTheCalendarTheCreateWentTo:
    """Creates go to calendars named by id, not to the path "primary". The
    read after one must ask that same calendar, or it finds nothing there
    and can find another calendar's event (review of pull request #22,
    item 4)."""

    @pytest.mark.parametrize("answer", [*NO_ANSWER, pytest.param((409, ID_IN_USE), id="409")])
    @pytest.mark.parametrize("named_by_caller", [True, False])
    def test_the_read_names_the_calendar_of_the_create(
        self, client_no_mocks, proxy, answer, named_by_caller
    ):
        proxy.create_answer = answer
        client_no_mocks.post(
            f"/calendars/{OTHER_CALENDAR}/events",
            json=BODY,
            params={"event_id": "0a1v9"} if named_by_caller else None,
        )
        (sent_id,) = proxy.sent_ids
        assert [(method, path) for method, path, _ in proxy.requests] == [
            ("POST", f"/calendar/v3/calendars/{OTHER_CALENDAR}/events"),
            ("GET", f"/calendar/v3/calendars/{OTHER_CALENDAR}/events/{sent_id}"),
        ]


class TestATentativeEventIsOnTheCalendar:
    """Google gives an event one of three statuses. "tentative" is an event
    that is there, as "confirmed" is (review of pull request #22, item 5)."""

    TENTATIVE = {"id": "0a1v9", "status": "tentative", "summary": "Maybe (made up)"}

    @pytest.mark.parametrize("answer", [*NO_ANSWER, pytest.param((409, ID_IN_USE), id="409")])
    def test_read_back_under_an_id_chosen_here_it_is_this_creates(
        self, client_no_mocks, proxy, answer, monkeypatch
    ):
        monkeypatch.setattr(calendar_server, "new_event_id", lambda: "0a1v9")
        proxy.create_answer = answer
        proxy.read_answer = (200, self.TENTATIVE)
        response = create(client_no_mocks)
        assert response.status_code == 200
        data = response.json()
        assert data["event_id_state"] == "created"
        assert data["event"] == self.TENTATIVE

    @pytest.mark.parametrize("answer", [*NO_ANSWER, pytest.param((409, ID_IN_USE), id="409")])
    def test_read_back_under_the_callers_id_it_exists(self, client_no_mocks, proxy, answer):
        proxy.create_answer = answer
        proxy.read_answer = (200, self.TENTATIVE)
        data = create(client_no_mocks, event_id="0a1v9").json()
        assert data["event_id_state"] == "exists"
        assert data["existing_event"] == self.TENTATIVE


class TestAfterNoUsableAnswerToACreateUnderTheCallersId:
    """An event found under an id the caller named may be from an earlier
    send, so it is shown, and this create is not reported as having made it."""

    @pytest.mark.parametrize("answer", NO_ANSWER)
    def test_an_event_under_the_id_is_shown_and_the_status_stays(
        self, client_no_mocks, proxy, answer
    ):
        proxy.create_answer = answer
        response = create(client_no_mocks, event_id="0a1v9")
        assert proxy.methods == ["POST", "GET"]
        assert response.status_code == expected_status(answer)
        data = response.json()
        assert set(data) == CREATE_KEYS
        assert data["success"] is False
        assert data["event"] is None
        assert data["requested_event_id"] == "0a1v9"
        assert data["event_id_state"] == "exists"
        assert data["existing_event"] == proxy.events["0a1v9"]
        assert data["warnings"] == []
        was = error_of_an_update(client_no_mocks, proxy)
        assert data["error"].startswith(was)
        assert "existing_event" in data["error"][len(was):]

    @pytest.mark.parametrize("answer", NO_ANSWER)
    @pytest.mark.parametrize("named_by_caller", [True, False])
    def test_a_deleted_event_under_the_id_is_reported_as_deleted(
        self, client_no_mocks, proxy, answer, named_by_caller, monkeypatch
    ):
        if not named_by_caller:
            monkeypatch.setattr(calendar_server, "new_event_id", lambda: "0a1v9")
        proxy.events["0a1v9"] = {"id": "0a1v9", "status": "cancelled", "summary": "Gone"}
        proxy.create_answer = answer
        response = create(client_no_mocks, **({"event_id": "0a1v9"} if named_by_caller else {}))
        assert response.status_code == expected_status(answer)
        data = response.json()
        assert data["success"] is False
        assert data["event"] is None
        assert data["event_id_state"] == "deleted"
        assert data["existing_event"]["status"] == "cancelled"
        was = error_of_an_update(client_no_mocks, proxy)
        assert data["error"].startswith(was)
        assert "deleted" in data["error"][len(was):]


EXISTS_SENTENCE = (
    "An event is on the calendar under the requested id and is shown in existing_event."
)
MAY_BE_ELSEWHERE_SENTENCE = (
    "This answer does not show that this request made it, and an event this "
    "request made may be under another id."
)
NOT_SENT_SENTENCE = "The proxy says this request was not sent, so this request did not make it."
# api-proxy's two 502s for a write it did not send to Google (its
# upstream.py). A create gets the first today. The second is one api-proxy
# gives only to a delete or an RSVP today (the lookup it makes before those
# writes failed); the match for it is kept as a guard, and it is tested here
# as that: a create answered in those words, should api-proxy ever send them.
NOT_SENT_ANSWERS = [
    pytest.param(
        (502, {
            "error": "backend_error",
            "message": (
                "Could not reach upstream calendar.example (ConnectError); "
                "the request was not sent"
            ),
        }),
        id="could-not-reach-upstream",
    ),
    pytest.param(
        (502, {
            "error": "backend_error",
            "message": (
                "The lookup before the write failed, so the write was not sent: "
                "made-up reason"
            ),
        }),
        id="words-of-a-delete-or-rsvp-lookup-kept-as-a-guard",
    ),
]


class TestWhatIsSaidOfAnEventUnderTheCallersId:
    """Under an id the caller named, an event found by the read is shown, and
    the words say what is established and no more (review of pull request
    #22, item 3)."""

    @pytest.mark.parametrize(
        "answer",
        [*LOST_ANSWERS, pytest.param((500, GOOGLE_FAILED), id="google-500"),
         pytest.param((503, GOOGLE_FAILED), id="google-503")],
    )
    @pytest.mark.parametrize("passes_ids", [True, False])
    def test_it_is_not_said_to_be_this_requests_or_an_earlier_ones(
        self, client_no_mocks, monkeypatch, answer, passes_ids
    ):
        """Behind a proxy that drops ids the event under the id is an older
        one, and the event this request made is under another id. The words
        fit both proxies."""
        proxy = install(monkeypatch, StandInProxy(passes_ids=passes_ids))
        proxy.events["0a1v9"] = {"id": "0a1v9", "status": "confirmed", "summary": "Older"}
        proxy.create_answer = answer
        response = create(client_no_mocks, event_id="0a1v9")
        data = response.json()
        assert data["event_id_state"] == "exists"
        assert data["existing_event"]["summary"] == "Older"
        was = error_of_an_update(client_no_mocks, proxy)
        assert data["error"].startswith(was)
        assert data["error"].endswith(f"{EXISTS_SENTENCE} {MAY_BE_ELSEWHERE_SENTENCE}")
        assert "not known" not in data["error"][len(was):]
        assert "earlier" not in data["error"][len(was):]
        if not passes_ids and answer is not httpx.ReadTimeout:
            # The event this request made is there, under an id Google chose.
            assert "googlechosen001" in proxy.events

    @pytest.mark.parametrize("answer", NOT_SENT_ANSWERS)
    def test_when_the_proxy_says_the_request_was_not_sent_this_request_did_not_make_it(
        self, client_no_mocks, proxy, answer
    ):
        """The first answer is the one api-proxy gives a create it could not
        send. The second is in words api-proxy gives only to a delete or an
        RSVP today; it is here because the match for it is kept as a guard
        (second review of pull request #22, item 4)."""
        proxy.events["0a1v9"] = {"id": "0a1v9", "status": "confirmed", "summary": "Older"}
        proxy.create_applies = False
        proxy.create_answer = answer
        response = create(client_no_mocks, event_id="0a1v9")
        assert response.status_code == 502
        data = response.json()
        assert data["event_id_state"] == "exists"
        was = error_of_an_update(client_no_mocks, proxy)
        assert data["error"].startswith(was)
        assert data["error"].endswith(f"{EXISTS_SENTENCE} {NOT_SENT_SENTENCE}")
        assert "may be under another id" not in data["error"]
        assert "not known" not in data["error"]

    @pytest.mark.parametrize("ending", ["!", "?"])
    @pytest.mark.parametrize("before", ["confirmed", "cancelled"])
    def test_a_message_that_ends_its_own_sentence_gets_no_second_full_stop(
        self, client_no_mocks, proxy, ending, before
    ):
        """A message ending in "!" or "?" has ended its sentence, as one
        ending in a full stop has: one space follows, and no full stop
        (second review of pull request #22, item 6)."""
        proxy.events["0a1v9"] = {"id": "0a1v9", "status": before, "summary": "Older"}
        proxy.create_applies = False
        proxy.create_answer = (
            500, {"error": "backend_error", "message": f"Made-up failure{ending}"}
        )
        error = create(client_no_mocks, event_id="0a1v9").json()["error"]
        was = error_of_an_update(client_no_mocks, proxy)
        assert was.endswith(ending)
        added = EXISTS_SENTENCE if before == "confirmed" else "The requested id belongs"
        assert error.startswith(f"{was} {added}")
        assert f"{ending}." not in error

    @pytest.mark.parametrize("answer", [*NO_ANSWER, *NOT_SENT_ANSWERS])
    @pytest.mark.parametrize("before", ["confirmed", "cancelled"])
    def test_the_added_sentence_is_set_off_from_the_proxys_message(
        self, client_no_mocks, proxy, answer, before
    ):
        """The proxy's 5xx messages do not end in a full stop; its "outcome
        unknown" text does. Either way one full stop and one space come
        before what is added (review of pull request #22, item 11)."""
        proxy.events["0a1v9"] = {"id": "0a1v9", "status": before, "summary": "Older"}
        proxy.create_applies = False
        proxy.create_answer = answer
        error = create(client_no_mocks, event_id="0a1v9").json()["error"]
        was = error_of_an_update(client_no_mocks, proxy)
        added = "An event is on the calendar" if before == "confirmed" else "The requested id belongs"
        separator = " " if was.endswith(".") else ". "
        assert error.startswith(f"{was}{separator}{added}")
        assert ".." not in error
        assert ". ." not in error

    def test_a_message_without_a_full_stop_gets_one(self, client_no_mocks, proxy):
        proxy.events["0a1v9"] = {"id": "0a1v9", "status": "confirmed", "summary": "Older"}
        proxy.create_answer = (500, GOOGLE_FAILED)
        error = create(client_no_mocks, event_id="0a1v9").json()["error"]
        assert error == (
            "Proxy error: Proxy server error: Backend Error. "
            f"{EXISTS_SENTENCE} {MAY_BE_ELSEWHERE_SENTENCE}"
        )

    @pytest.mark.parametrize(
        "message",
        [
            pytest.param("Backend Error: the reply was not sent", id="not-sent-in-other-words"),
            pytest.param("not sent", id="the-two-words-alone"),
            pytest.param("The Request Was Not Sent", id="another-case"),
            pytest.param("THE WRITE WAS NOT SENT", id="upper-case"),
        ],
    )
    def test_only_api_proxys_own_words_in_its_own_case_are_read_as_not_sent(
        self, client_no_mocks, proxy, message
    ):
        """A looser match would tell more callers "this request did not make
        it", which is the dangerous side. The match is to api-proxy's two
        phrases as it writes them (second review of pull request #22,
        item 3)."""
        proxy.events["0a1v9"] = {"id": "0a1v9", "status": "confirmed", "summary": "Older"}
        proxy.create_answer = (500, {"error": "backend_error", "message": message})
        data = create(client_no_mocks, event_id="0a1v9").json()
        assert data["event_id_state"] == "exists"
        assert NOT_SENT_SENTENCE not in data["error"]
        assert data["error"].endswith(f"{EXISTS_SENTENCE} {MAY_BE_ELSEWHERE_SENTENCE}")

    def test_a_google_error_is_not_read_as_not_sent(self, client_no_mocks, proxy):
        """The words for "not sent" are api-proxy's own; a failure that does
        not carry them gets the sentence that claims less."""
        proxy.create_answer = (500, GOOGLE_FAILED)
        proxy.events["0a1v9"] = {"id": "0a1v9", "status": "confirmed", "summary": "Older"}
        data = create(client_no_mocks, event_id="0a1v9").json()
        assert NOT_SENT_SENTENCE not in data["error"]

    def test_an_unknown_outcome_is_not_read_as_not_sent_whatever_its_words(
        self, client_no_mocks, proxy
    ):
        """ "backend_outcome_unknown" is the proxy saying the request may have
        reached Google. Its message is not searched for "not sent"."""
        proxy.events["0a1v9"] = {"id": "0a1v9", "status": "confirmed", "summary": "Older"}
        proxy.create_answer = (502, {
            "error": "backend_outcome_unknown",
            "message": "made-up text in which the request was not sent appears",
        })
        response = create(client_no_mocks, event_id="0a1v9")
        assert response.status_code == 504
        data = response.json()
        assert data["event_id_state"] == "exists"
        assert data["error"].endswith(f"{EXISTS_SENTENCE} {MAY_BE_ELSEWHERE_SENTENCE}")

    def test_not_used_does_not_say_the_id_is_free(self, client_no_mocks, older_proxy):
        """Behind a proxy that drops ids, a create under an id that an
        existing event holds succeeds under another id and says "not_used".
        That is about this create; the older event is still under the id."""
        older_proxy.events["0a1v9"] = {"id": "0a1v9", "status": "confirmed", "summary": "Older"}
        response = create(client_no_mocks, event_id="0a1v9")
        assert response.status_code == 200
        data = response.json()
        assert data["event_id_state"] == "not_used"
        assert data["event"]["id"] == "googlechosen001"
        assert data["existing_event"] is None
        assert set(older_proxy.events) == {"0a1v9", "googlechosen001"}


class TestAnOlderProxyAndNoUsableAnswer:
    """The id never reached Google, so the read finds nothing while the event
    is on the calendar under another id. "Not found" must not become "failed"
    or "not created"."""

    @pytest.mark.parametrize("answer", LOST_ANSWERS)
    @pytest.mark.parametrize("named_by_caller", [True, False])
    def test_a_lost_answer_stays_unknown(
        self, client_no_mocks, older_proxy, answer, named_by_caller
    ):
        older_proxy.create_answer = answer
        response = create(client_no_mocks, **({"event_id": "0a1v9"} if named_by_caller else {}))
        # The create did land, under Google's id.
        assert list(older_proxy.events) == ["googlechosen001"]
        assert older_proxy.methods == ["POST", "GET"]
        assert response.status_code == 504
        data = response.json()
        assert data["success"] is False
        assert data["event"] is None
        assert data["requested_event_id"] == older_proxy.sent_ids[0]
        assert data["event_id_state"] == "unconfirmed"
        assert data["existing_event"] is None
        assert data["error"].startswith("Outcome unknown: ")
        assert data["error"] == error_of_an_update(client_no_mocks, older_proxy)

    @pytest.mark.parametrize("answer", SERVER_ERRORS)
    def test_a_5xx_is_answered_as_it_was(self, client_no_mocks, older_proxy, answer):
        older_proxy.create_answer = answer
        response = create(client_no_mocks)
        assert response.status_code == 502
        data = response.json()
        assert data["event_id_state"] == "unconfirmed"
        assert data["error"] == error_of_an_update(client_no_mocks, older_proxy)


def lose_the_answer(proxy: StandInProxy) -> None:
    """The next create's answer is lost, and so is the read after it."""
    proxy.create_answer = httpx.ReadError
    proxy.read_answer = httpx.ReadError


def answer_normally(proxy: StandInProxy) -> None:
    proxy.create_applies = True
    proxy.create_answer = None
    proxy.read_answer = None


# Reads after a 409 that show neither an event under the id nor a deleted one.
# The first two answer that nothing is under the id; the rest failed or gave
# nothing usable.
READS_THAT_ANSWER_NOT_FOUND = [(404, NOT_FOUND), (410, {"error": "backend_error", "message": "Gone"})]
READS_THAT_SHOW_NOTHING = [
    pytest.param(READS_THAT_ANSWER_NOT_FOUND[0], id="not-found"),
    pytest.param(READS_THAT_ANSWER_NOT_FOUND[1], id="gone"),
    *UNREADABLE_READS,
]
# What a 409 answer says about the read (second review of pull request #22,
# item 1): a read that failed is not worded as one that found nothing.
READ_ANSWERED_NOT_FOUND = "The read of the event by that id answered that nothing is under it."
READ_FAILED = (
    "The read of the event by that id failed or gave no usable answer, so it "
    "shows nothing about what is under the id."
)
MAY_HOLD_THE_ID = (
    "For a create that carries an id, a 409 is how an id already in use is "
    "refused, so something may hold the requested id."
)
LOOK_IT_UP = "Look the event up, by that id and in a list or search, before creating it again."


def read_sentence(read) -> str:
    return READ_ANSWERED_NOT_FOUND if read in READS_THAT_ANSWER_NOT_FOUND else READ_FAILED

IN_USE_ANSWERS = [
    pytest.param(ID_IN_USE, id="googles-409"),
    pytest.param({"error": "backend_error", "message": "Conflict"}, id="another-409"),
    pytest.param(b"<html>Conflict</html>", id="409-not-json"),
]


class TestSendingACreateAgainUnderTheSameId:
    def test_when_the_first_one_landed_no_second_event_is_made(self, client_no_mocks, proxy):
        lose_the_answer(proxy)
        first = create(client_no_mocks)
        assert first.status_code == 504
        event_id = first.json()["requested_event_id"]
        assert first.json()["event_id_state"] == "unconfirmed"
        assert list(proxy.events) == [event_id]  # it did land

        answer_normally(proxy)
        proxy.requests.clear()
        second = create(client_no_mocks, event_id=event_id)

        assert list(proxy.events) == [event_id]  # and there is still one
        assert proxy.methods == ["POST", "GET"]
        assert second.status_code == 409
        data = second.json()
        assert set(data) == CREATE_KEYS
        assert data["success"] is False
        assert data["event"] is None
        assert data["requested_event_id"] == event_id
        assert data["event_id_state"] == "exists"
        assert data["existing_event"] == proxy.events[event_id]
        assert data["existing_event"]["summary"] == BODY["summary"]
        assert data["error"] == (
            "The proxy answered 409 to this create (The requested identifier "
            "already exists.). An event is on the calendar under the requested "
            "id and is shown in existing_event."
        )
        assert data["warnings"] == []

    def test_when_the_first_one_did_not_land_the_event_is_made_once(
        self, client_no_mocks, proxy
    ):
        lose_the_answer(proxy)
        proxy.create_applies = False
        first = create(client_no_mocks)
        assert first.status_code == 504
        event_id = first.json()["requested_event_id"]
        assert proxy.events == {}

        answer_normally(proxy)
        second = create(client_no_mocks, event_id=event_id)

        assert second.status_code == 200
        data = second.json()
        assert data["success"] is True
        assert data["event"]["id"] == event_id
        assert data["event_id_state"] == "created"
        assert list(proxy.events) == [event_id]

    def test_against_an_older_proxy_it_makes_a_second_event_and_says_the_id_was_not_used(
        self, client_no_mocks, older_proxy
    ):
        """No protection without api-proxy's side of this: the answer must
        not suggest there was any."""
        lose_the_answer(older_proxy)
        first = create(client_no_mocks)
        assert first.status_code == 504
        event_id = first.json()["requested_event_id"]
        assert first.json()["event_id_state"] == "unconfirmed"

        answer_normally(older_proxy)
        second = create(client_no_mocks, event_id=event_id)

        assert second.status_code == 200
        data = second.json()
        assert data["success"] is True
        assert data["event_id_state"] == "not_used"
        assert data["event"]["id"] == "googlechosen002"
        assert data["requested_event_id"] == event_id
        assert list(older_proxy.events) == ["googlechosen001", "googlechosen002"]


class TestAnIdAlreadyInUse:
    """A 409 says the id is taken, possibly by a deleted event. The event is
    read by the id before anything is said about what holds it."""

    @pytest.mark.parametrize("body", IN_USE_ANSWERS)
    def test_a_live_event_holds_it(self, client_no_mocks, proxy, body):
        proxy.events["0a1v9"] = {"id": "0a1v9", "status": "confirmed", "summary": "Earlier"}
        proxy.create_answer = (409, body)
        response = create(client_no_mocks, event_id="0a1v9")
        assert response.status_code == 409
        data = response.json()
        assert data["success"] is False
        assert data["event"] is None
        assert data["event_id_state"] == "exists"
        assert data["existing_event"] == proxy.events["0a1v9"]
        assert "is on the calendar" in data["error"]

    @pytest.mark.parametrize("body", IN_USE_ANSWERS)
    @pytest.mark.parametrize("named_by_caller", [True, False])
    def test_a_deleted_event_holds_it(
        self, client_no_mocks, proxy, body, named_by_caller, monkeypatch
    ):
        if not named_by_caller:
            monkeypatch.setattr(calendar_server, "new_event_id", lambda: "0a1v9")
        proxy.events["0a1v9"] = {"id": "0a1v9", "status": "confirmed", "summary": "Earlier"}
        proxy.delete("0a1v9")
        proxy.create_answer = (409, body)
        response = create(client_no_mocks, **({"event_id": "0a1v9"} if named_by_caller else {}))
        assert proxy.methods == ["POST", "GET"]
        assert response.status_code == 409
        data = response.json()
        assert set(data) == CREATE_KEYS
        assert data["success"] is False
        assert data["event"] is None
        assert data["event_id_state"] == "deleted"
        assert data["existing_event"]["status"] == "cancelled"
        assert "deleted event" in data["error"]
        assert "is on the calendar" not in data["error"]
        assert data["warnings"] == []

    @pytest.mark.parametrize("read", READS_THAT_SHOW_NOTHING)
    def test_under_the_callers_id_what_holds_it_cannot_be_read(
        self, client_no_mocks, proxy, read
    ):
        proxy.events["0a1v9"] = {"id": "0a1v9", "status": "confirmed", "summary": "Earlier"}
        proxy.read_answer = read
        response = create(client_no_mocks, event_id="0a1v9")
        assert proxy.methods == ["POST", "GET"]
        assert response.status_code == 409
        data = response.json()
        assert data["success"] is False
        assert data["event"] is None
        assert data["event_id_state"] == "unconfirmed"
        assert data["existing_event"] is None
        # This is where a create sent again under the id of an earlier answer
        # ends when the read fails: the event is there. The words must not
        # read as "nothing is there" (second review, item 1).
        assert data["error"] == (
            "The proxy answered 409 to this create (The requested identifier "
            f"already exists.). {MAY_HOLD_THE_ID} {read_sentence(read)} {LOOK_IT_UP}"
        )

    def test_the_words_claim_only_what_the_proxy_said(self, client_no_mocks, older_proxy):
        """A proxy that drops ids never showed Google the id, so a 409 from
        it is not Google saying the id is in use. The answer repeats the
        proxy's words, says what a 409 to a create with an id usually is and
        what the read answered, and does not state as a fact that the id is
        held (review of pull request #22, item 10; second review, item 1)."""
        older_proxy.create_applies = False
        older_proxy.create_answer = (409, {"error": "backend_error", "message": "Conflict"})
        response = create(client_no_mocks, event_id="0a1v9")
        assert response.status_code == 409
        data = response.json()
        assert data["event_id_state"] == "unconfirmed"
        assert data["error"] == (
            "The proxy answered 409 to this create (Conflict). For a create that "
            "carries an id, a 409 is how an id already in use is refused, so "
            "something may hold the requested id. The read of the event by that "
            "id answered that nothing is under it. Look the event up, by that id "
            "and in a list or search, before creating it again."
        )
        assert "Event id already in use" not in data["error"]
        assert "what holds the id" not in data["error"]
        assert "is on the calendar" not in data["error"]

    @pytest.mark.parametrize("named_by_caller", [True, False])
    def test_the_words_for_a_deleted_event(
        self, client_no_mocks, proxy, named_by_caller, monkeypatch
    ):
        if not named_by_caller:
            monkeypatch.setattr(calendar_server, "new_event_id", lambda: "0a1v9")
        proxy.events["0a1v9"] = {"id": "0a1v9", "status": "cancelled", "summary": "Gone"}
        data = create(client_no_mocks, **({"event_id": "0a1v9"} if named_by_caller else {})).json()
        assert data["error"] == (
            "The proxy answered 409 to this create (The requested identifier "
            "already exists.). The requested id belongs to a deleted event, "
            "shown in existing_event."
        )

    @pytest.mark.parametrize("read", READS_THAT_SHOW_NOTHING)
    @pytest.mark.parametrize("body", IN_USE_ANSWERS)
    def test_under_an_id_chosen_here_an_unreadable_409_is_an_unknown_outcome(
        self, client_no_mocks, proxy, body, read, monkeypatch
    ):
        """The id was made for this create and sent once, so a 409 for it
        means the event this create made is very probably there. When the
        read does not show it, the answer is the one an unknown create gets
        (504), not a refusal: callers read a 4xx as "not made"."""
        monkeypatch.setattr(calendar_server, "new_event_id", lambda: "0a1v9")
        proxy.create_answer = (409, body)  # the insert is applied, then refused
        proxy.read_answer = read
        response = create(client_no_mocks)
        assert list(proxy.events) == ["0a1v9"]  # the event is there
        assert proxy.methods == ["POST", "GET"]
        assert response.status_code == 504
        data = response.json()
        assert set(data) == CREATE_KEYS
        assert data["success"] is False
        assert data["event"] is None
        assert data["requested_event_id"] == "0a1v9"
        assert data["event_id_state"] == "unconfirmed"
        assert data["existing_event"] is None
        assert data["warnings"] == []
        error = data["error"]
        assert error.startswith("Outcome unknown: the proxy answered 409 to this create (")
        assert "chosen by this server for this request and sent once" in error
        assert "very probably exists under requested_event_id" in error
        assert "before creating it again" in error
        assert "is on the calendar" not in error
        if isinstance(body, dict):
            assert body["message"] in error
        # "Very probably exists" is said for a proxy that passes ids on, and
        # the other case is said beside it (second review, item 2).
        assert "Where the proxy passes ids on to Google" in error
        assert "Behind a proxy that drops ids nothing is under that id" in error
        assert "which is how Google refuses" not in error
        assert read_sentence(read) in error

    def test_the_words_of_the_504_fit_a_proxy_that_drops_ids_too(
        self, client_no_mocks, older_proxy, monkeypatch
    ):
        """The server-chosen side of test_the_words_claim_only_what_the_proxy_said:
        a proxy that drops ids answers a bare 409 and nothing was made. The
        504 does not say an event is under the id; it says where that would
        hold and where it would not (second review of pull request #22,
        item 2)."""
        monkeypatch.setattr(calendar_server, "new_event_id", lambda: "0a1v9")
        older_proxy.create_applies = False
        older_proxy.create_answer = (409, {"error": "backend_error", "message": "Conflict"})
        response = create(client_no_mocks)
        assert older_proxy.events == {}
        assert response.status_code == 504
        data = response.json()
        assert data["event_id_state"] == "unconfirmed"
        assert data["error"] == (
            "Outcome unknown: the proxy answered 409 to this create (Conflict). "
            "The id was chosen by this server for this request and sent once. "
            "Where the proxy passes ids on to Google, a 409 is how an id already "
            "in use is refused, so an event made by this request very probably "
            "exists under requested_event_id. Behind a proxy that drops ids "
            "nothing is under that id, and an event made by this request would "
            "be under another. The read of the event by that id answered that "
            "nothing is under it. Look the event up, by that id and in a list or "
            "search, before creating it again."
        )

    @pytest.mark.parametrize("body", IN_USE_ANSWERS)
    def test_a_live_event_under_an_id_chosen_here_is_this_creates(
        self, client_no_mocks, proxy, body
    ):
        """The id was made for this create and sent once. If the create is
        answered 409 and the event is there, the request reached Google
        twice on the way, and the first arrival made the event."""
        proxy.create_answer = (409, body)
        response = create(client_no_mocks)
        (sent_id,) = proxy.sent_ids
        assert proxy.methods == ["POST", "GET"]
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert data["event"] == proxy.events[sent_id]
        assert data["event_id_state"] == "created"
        assert data["existing_event"] is None
        assert len(data["warnings"]) == 1

    @pytest.mark.parametrize(
        "method,path,body",
        [
            ("PUT", f"{EVENTS_PATH}/e1", BODY),
            ("PATCH", f"{EVENTS_PATH}/e1", {"summary": "Renamed"}),
            ("POST", f"{EVENTS_PATH}/e1/respond", {"response_status": "accepted"}),
        ],
    )
    def test_a_409_to_another_write_is_answered_as_before(
        self, client_no_mocks, proxy, method, path, body
    ):
        proxy.create_applies = False
        proxy.create_answer = (409, ID_IN_USE)
        response = client_no_mocks.request(method, path, json=body)
        assert response.status_code == 502
        data = response.json()
        assert set(data) == DETAIL_KEYS
        assert data["error"] == (
            "Proxy rejected the request (409): The requested identifier already exists."
        )
        assert proxy.methods == [method]


# ----------------------------------------------------------------------------
# Rules every answer keeps to, over a grid of what the proxy can do
# ----------------------------------------------------------------------------

GRID_CREATE_ANSWERS = [
    None,
    httpx.ReadError,
    httpx.ReadTimeout,
    httpx.DecodingError,
    httpx.ConnectError,
    (502, OUTCOME_UNKNOWN),
    (200, b"OK"),
    (500, GOOGLE_FAILED),
    (503, GOOGLE_FAILED),
    (502, {"error": "backend_error", "message": "the request was not sent"}),
    (409, ID_IN_USE),
    (403, REJECTED),
    (400, {"error": "proxy_error", "message": "Invalid calendarId"}),
    (404, NOT_FOUND),
    (300, []),
    (200, {"status": "confirmed", "summary": "no id"}),
]
GRID_READ_ANSWERS = [
    None,
    (404, NOT_FOUND),
    httpx.ReadTimeout,
    (500, GOOGLE_FAILED),
    (200, {"id": "someoneelse01", "status": "confirmed"}),
    (200, {"id": "0a1v9"}),
]
GRID_EVENTS_BEFORE = {
    "none": {},
    "live": {"0a1v9": {"id": "0a1v9", "status": "confirmed", "summary": "Earlier"}},
    "deleted": {"0a1v9": {"id": "0a1v9", "status": "cancelled", "summary": "Earlier"}},
}


def test_what_every_answer_to_a_create_keeps_to(client_no_mocks, monkeypatch, subtests):
    grid = itertools.product(
        [True, False],  # the proxy passes ids on, or drops them
        [True, False],  # the caller named the id, or this server chose it
        [True, False],  # the create is carried out, or not
        GRID_CREATE_ANSWERS,
        GRID_READ_ANSWERS,
        GRID_EVENTS_BEFORE,
    )
    cases = 0
    for passes_ids, named, applies, create_answer, read_answer, before in grid:
        if before != "none" and not named:
            continue  # an id chosen here is new: nothing is under it yet
        cases += 1
        proxy = install(monkeypatch, StandInProxy(passes_ids=passes_ids))
        proxy.events = dict(GRID_EVENTS_BEFORE[before])
        proxy.create_applies = applies
        proxy.create_answer = create_answer
        proxy.read_answer = read_answer
        if create_answer is None and not applies:
            proxy.create_answer = (403, REJECTED)  # the stand-in has to answer something
        with subtests.test(
            passes_ids=passes_ids, named=named, applies=applies,
            create=str(create_answer), read=str(read_answer), before=before,
        ):
            response = create(client_no_mocks, **({"event_id": "0a1v9"} if named else {}))
            data = response.json()
            state = data["event_id_state"]
            requested = data["requested_event_id"]

            assert set(data) == CREATE_KEYS
            # The create is sent once, under the id the answer names.
            assert proxy.sent_ids == [requested]
            assert proxy.methods.count("GET") <= 1
            # 200, success and the two states of a made event go together.
            assert (response.status_code == 200) == data["success"]
            assert data["success"] == (state in ("created", "not_used"))
            if not data["success"]:
                assert data["event"] is None
                assert data["error"]
            # "created" is only said of an event that carries the id and is
            # on the stand-in's calendar, not deleted.
            if state == "created":
                assert data["event"]["id"] == requested
                assert proxy.events[requested] == data["event"]
                assert data["event"]["status"] != "cancelled"
            # "not_used" is said of an event that does not carry the id.
            if state == "not_used":
                assert not (isinstance(data["event"], dict) and data["event"].get("id") == requested)
            # An event is shown beside a failure only when a read returned it
            # under the id, and "exists" only for an id the caller named.
            if state in ("exists", "deleted"):
                assert response.status_code in (409, 502, 504)
                assert data["existing_event"] == proxy.events[requested]
                assert (data["existing_event"]["status"] == "cancelled") == (state == "deleted")
            else:
                assert data["existing_event"] is None
            if state == "exists":
                assert named
            # Under an id the caller named, "created" is only said when the
            # proxy's own answer to the create showed the event. A success
            # established by reading the event back carries a warning, and is
            # given only for an id chosen here.
            if named and state == "created":
                assert create_answer is None
            if data["warnings"]:
                assert state == "created" and not named and create_answer is not None
            elif state == "created":
                assert create_answer is None
            # Against a proxy that drops the id, with nothing under the id
            # beforehand, no answer says the id names an event.
            if not passes_ids and before == "none":
                assert state in ("not_used", "unconfirmed")
                assert not (isinstance(data["event"], dict) and data["event"].get("id") == requested)
            # A 409 is given only when the proxy's answer to the create was one.
            if response.status_code == 409:
                assert create_answer == (409, ID_IN_USE) or (
                    create_answer is None and passes_ids and before != "none"
                )
            # Under an id chosen here a 409 is given only with a deleted
            # event to show. Without one, and without the event, the proxy's
            # 409 is answered as an unknown outcome.
            if response.status_code == 409 and not named:
                assert state == "deleted"
            if create_answer == (409, ID_IN_USE) and not named and state == "unconfirmed":
                assert response.status_code == 504
                assert data["error"].startswith("Outcome unknown: ")
    assert cases == 2 * 16 * 6 * (2 * 3 + 2 * 1)


def test_an_internal_error_names_the_id_too(client_no_mocks, proxy):
    """A 3xx with a body that is not an object is a 500 here, as before; the
    id that was sent is still in the answer, and no read follows."""
    proxy.create_answer = (300, [])
    response = create(client_no_mocks)
    assert response.status_code == 500
    data = response.json()
    assert data["requested_event_id"] == proxy.sent_ids[0]
    assert data["event_id_state"] == "unconfirmed"
    assert proxy.methods == ["POST"]
