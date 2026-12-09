var EXAMPLES = {
  "cited": [
    {
      "q": "what does Content-Type indicate",
      "sec": "8.3",
      "title": "Content-Type",
      "page": 312,
      "score": 12.95,
      "quote": "The \"Content-Type\" header field indicates the media type of the associated representation: either the representation enclosed in the message content or the selected representation, as determined by the message semantics.",
      "context": "The \"Content-Type\" header field indicates the media type of the associated representation: either the representation enclosed in the message content..."
    },
    {
      "q": "which status code means not found",
      "sec": "15.5.5",
      "title": "404 Not Found",
      "page": 350,
      "score": 19.22,
      "quote": "The 404 (Not Found) status code indicates that the origin server did not find a current representation for the target resource or is not willing to disclose that one exists.",
      "context": "The 404 (Not Found) status code indicates that the origin server did not find a current representation for the target resource or is not willing to..."
    },
    {
      "q": "when is 403 Forbidden used",
      "sec": "15.5.4",
      "title": "403 Forbidden",
      "page": 350,
      "score": 32.04,
      "quote": "The 403 (Forbidden) status code indicates that the server understood the request but refuses to fulfill it.",
      "context": "The 403 (Forbidden) status code indicates that the server understood the request but refuses to fulfill it. A server that wishes to make public why..."
    },
    {
      "q": "how long should a client wait before retrying",
      "sec": "15.6.4",
      "title": "503 Service Unavailable",
      "page": 352,
      "score": 21.91,
      "quote": "The server MAY send a Retry-After header field (Section 10.2.3) to suggest an appropriate amount of time for the client to wait before retrying the request. | *Note:* The existence of the 503 status code does not imply | that a...",
      "context": "The 503 (Service Unavailable) status code indicates that the server is currently unable to handle the request due to a temporary overload or..."
    },
    {
      "q": "what is an idempotent method",
      "sec": "9.2.2",
      "title": "Idempotent Methods",
      "page": 320,
      "score": 18.8,
      "quote": "A request method is considered \"idempotent\" if the intended effect on the server of multiple identical requests with that method is the same as the effect for a single such request.",
      "context": "A request method is considered \"idempotent\" if the intended effect on the server of multiple identical requests with that method is the same as the..."
    },
    {
      "q": "what does 206 Partial Content mean",
      "sec": "15.3.7",
      "title": "206 Partial Content",
      "page": 345,
      "score": 26.38,
      "quote": "The 206 (Partial Content) status code indicates that the server is successfully fulfilling a range request for the target resource by transferring one or more parts of the selected representation.",
      "context": "The 206 (Partial Content) status code indicates that the server is successfully fulfilling a range request for the target resource by transferring..."
    },
    {
      "q": "when is 304 Not Modified used",
      "sec": "15.4.5",
      "title": "304 Not Modified",
      "page": 348,
      "score": 25.27,
      "quote": "The 304 (Not Modified) status code indicates that a conditional GET or HEAD request has been received and would have resulted in a 200 (OK) response if it were not for the fact that the condition evaluated to false.",
      "context": "The 304 (Not Modified) status code indicates that a conditional GET or HEAD request has been received and would have resulted in a 200 (OK) response..."
    },
    {
      "q": "which methods are safe",
      "sec": "9.2.1",
      "title": "Safe Methods",
      "page": 319,
      "score": 15.62,
      "quote": "Request methods are considered \"safe\" if their defined semantics are essentially read-only; i.e., the client does not request, and does not expect, any state change on the origin server as a result of applying a safe method to a...",
      "context": "Request methods are considered \"safe\" if their defined semantics are essentially read-only; i.e., the client does not request, and does not expect,..."
    },
    {
      "q": "what is the purpose of the Host header",
      "sec": "7.2",
      "title": "Host and :authority",
      "page": 308,
      "score": 12.15,
      "quote": "The \"Host\" header field in a request provides the host and port information from the target URI, enabling the origin server to distinguish among resources while servicing requests for multiple host names.",
      "context": "The \"Host\" header field in a request provides the host and port information from the target URI, enabling the origin server to distinguish among..."
    },
    {
      "q": "what does the Vary header do",
      "sec": "12.5.5",
      "title": "Vary",
      "page": 335,
      "score": 12.03,
      "quote": "An origin server SHOULD generate a Vary header field on a cacheable response when it wishes that response to be selectively reused for subsequent requests.",
      "context": "2. To inform user agent recipients that this response was subject to content negotiation (Section 12) and a different representation might be sent in..."
    }
  ],
  "refused": [
    {
      "q": "how do i bake sourdough bread",
      "reason": "no passage in the document matched the question"
    },
    {
      "q": "what is the capital of mongolia",
      "reason": "the document contains no passage about this"
    }
  ]
};
