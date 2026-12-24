# ADR 0008: Front end and containers

- **Status:** Accepted (not yet deployed)

## Decisions

- **The front end is Streamlit,** and it calls the API over HTTP like any other client, so
  permissions, rate limits, the cost cap and traces apply to it.
- **Answers stream before they are checked.** `POST /query/stream` sends tokens as the model
  writes them, then a `final` event with the checked response, which the client must show in
  their place. So an answer that turns out to have no citation is visible briefly, then
  withdrawn. The alternative, showing only progress until the checks pass, was rejected for
  the slower first word.
- **Personal data is still redacted while streaming.** The end of the text is held back until
  a number or address can be seen whole.
- **Only the pipeline streams tokens.** The agent's answer arrives inside a tool call, so it
  reports its steps and then the answer.
- **Spend is capped per day** across all callers (`MAX_DAILY_COST_USD`), from the traces. It
  is soft: running questions can pass it, and nothing counts if traces cannot be written. Set
  a limit in the Claude Console too.
- **The front end vouches for its visitors' addresses** with `PROXY_SECRET`, so that rate
  limits are per visitor.
- **Docker first, hosting later.** One image runs ingest, API and front end.
  `docker compose --profile app up` starts all of it. CI builds the image and pushes nothing.

## Not done

A public host, a managed database, production secrets and deployment on merge. The host needs
a few GB of memory for the local embedding model. Behind its proxy, the address Streamlit
reports must be checked, or visitors will share one rate limit.
