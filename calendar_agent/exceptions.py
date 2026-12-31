"""Custom exceptions for the Calendar Agent."""


class ProxyError(Exception):
    """Base exception for proxy-related errors."""

    pass


class ProxyAuthError(ProxyError):
    """Raised when authentication with the proxy fails (401)."""

    pass


class ProxyForbiddenError(ProxyError):
    """Raised when the proxy returns 403: an operation blocked by policy or
    rejected by the operator (the proxy blocks in-line while a human approves
    mutations; 403 means rejection or operator timeout, never "pending")."""

    pass


class ProxyNotFoundError(ProxyError):
    """Raised when the proxy returns 404: the calendar or event does not exist.

    Distinct from a generic upstream failure because "the event is gone" is
    the expected, successful answer when verifying that a delete took effect."""

    pass


class ProxyRequestError(ProxyError):
    """Raised when the proxy answers a 4xx other than 401/403/404/410.

    404 and 410 are ``ProxyNotFoundError`` (raised first, so a real proxy
    404 never reaches this class).

    ``status_code`` is the proxy's status and ``str(e)`` its message (the
    ``detail`` string it sent). calendar_server.error_status_code passes 400
    through to the caller and maps every other status here to 502."""

    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code


class ProxyServerError(ProxyError):
    """Raised when the proxy answers with a 5xx status.

    Handled as a plain ``ProxyError`` (an upstream failure, 502) everywhere
    but one place: after a create, where Google can have made the event
    before it failed, the event is read back by the id the create was sent
    under (issue #18). A request that could not be connected, and any other
    transport failure, stays a plain ``ProxyError``."""

    pass


class ProxyOutcomeUnknownError(ProxyError):
    """Raised when it is not known what became of a request.

    For a write: it may or may not have been applied. Raised directly when the
    proxy answers a write with a 502 whose ``error`` is
    ``backend_outcome_unknown`` (the request may have reached Google, but no
    complete answer came back), or when the connection to the proxy breaks
    under a write (issue #13), or when the proxy's answer to a write arrived
    and could not be read: it could not be decoded (and its status was not a
    4xx, or a 5xx other than 502, which keep their own meaning), or it was a 2xx whose body is
    not a JSON object (issue #19). Callers must verify by re-reading the
    resource, not assume failure.

    The subclass ProxyTimeoutError is raised for a read that timed out as well.
    That read changed nothing, but it is answered in the same words (504,
    "Outcome unknown")."""

    pass


class ProxyTimeoutError(ProxyOutcomeUnknownError):
    """Raised when the proxy doesn't respond before the client-side timeout.

    The operation's outcome is unknown: a confirmation-gated mutation may
    still execute if the operator approves after this client gave up. Callers
    must verify by re-reading the resource, not assume failure."""

    pass


class ProxyConfigError(ProxyError):
    """Raised when the proxy client's configuration is internally unsafe."""

    pass


class RsvpCalendarRefusedError(Exception):
    """Raised when POST .../respond names a calendar that is not the
    authenticated user's own (Brian's decision, 2026-09-04).

    A local refusal, not a proxy answer: the request is never forwarded.
    ``calendar_server.error_status_code`` maps it to 400, alongside the
    proxy 400s, because it is the caller's request that is wrong."""

    pass


class LLMError(Exception):
    """Raised when LLM operations fail."""

    pass
