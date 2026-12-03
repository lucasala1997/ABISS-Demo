# Live API contract (GUI ↔ local gateway)

The Live screen talks to a **local gateway** that forwards to the HPC (vLLM pods). The gateway is not
part of this repo. The GUI uses it when `VITE_LIVE_API_URL` is set **and** `GET /live/health`
answers within 3 s with a status other than `down`. Otherwise it uses `MockLiveAdapter` and
says so in the UI (`mock`, or `offline · mock` when the URL is set but unreachable).

Client: `src/live/HttpLiveAdapter.ts`. Types: `src/live/LiveAdapter.ts`.

## Endpoints

```
GET  /live/health
     -> { status: "ok" | "degraded" | "down", backend: string, models: string[] }

POST /live/sessions
     body { db_id, nlq, evidence?: string[], mode, agent_model?, human_role: "agent" | "user" }
     -> { session_id }

POST /live/sessions/{id}/turns
     body { action: "clarification" | "sql" | "feedback" | "reply", text?: string, sql?: string }
     -> { accepted: true }

GET  /live/sessions/{id}/events        (Server-Sent Events)
     events: agent_turn | council_vote | user_reply | terminal | error
     each event: { type, payload, latency_ms, model? }
```

- `mode` is a `category_modes[].id` of the demo JSON (`ground_truth`, `predicted`, `taxonomy_only`, `taxonomy_free`). The GUI currently sends `taxonomy_free`.
- `human_role: "agent"` — the visitor plays the Text-to-SQL system ("You are the agent"). The visitor sends `clarification`, `sql` or `feedback`; the council answers clarifications.
- `human_role: "user"` — the visitor plays the user ("Ask the agent"). The agent model takes the first turn on its own after the session is created; the visitor answers clarifications with `reply`.
- SSE events may be sent as named events (`event: council_vote`) or as plain `message` events; in both cases `data:` is the JSON object below.
- CORS: the gateway must allow the GUI origin (e.g. `http://localhost:4173`).

## Event payloads

| type | payload | notes |
|---|---|---|
| `council_vote` | `{ label: "relevant" \| "technical" \| "irrelevant" }` | one per council model, `model` set |
| `user_reply` | `{ label, text, bypassed?: boolean }` | `label` is the majority (tie → `irrelevant`); `bypassed: true` for direct refusals on unanswerable NLQs |
| `agent_turn` | `{ action: "clarification" \| "sql" \| "feedback", text?, sql? }` | `model` set to the agent |
| `terminal` | `{ action: "sql" \| "feedback", by: "agent" \| "human", text?, sql?, correct?: boolean }` | ends the dialogue; `correct` if the gateway evaluates it |
| `error` | `{ message, code? }` | `code: "turn_limit"` when a 4th clarification is sent; HTTP-like codes (e.g. `504`) for backend failures |

`latency_ms` is the backend time for that event, measured from the turn that triggered it. The GUI also measures
wall-clock latency itself and shows that one.

## Rules the gateway must enforce

- At most `simulated_user.max_clarification_turns` (3) clarifications per session; after that only `sql` / `feedback`.
- Allowed labels by type: answerable → technical | irrelevant; ambiguous → all three; unanswerable → direct refusal (council bypassed).
- Never send the ground-truth SQL or the hidden knowledge to the client in `human_role: "agent"` sessions except inside a `user_reply` text produced by the council.

## Timeouts

HPC calls can take 60–100 s and return intermittent 504s. The GUI gives up on a turn after **120 s**
(`LIVE_TURN_TIMEOUT_MS` in `src/config.ts`) and offers **Switch to replay**, which opens the Four Modes replay
of the same example. A gateway that knows a call failed should send an `error` event immediately rather than wait.
