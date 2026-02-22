# A2A Orchestrator with Shared Chat History

Multi-agent orchestrator with shared conversation state. One History API, one Orchestrator, two specialized agents – all sharing context via `chatId` in metadata.

## Architecture

```
                                    ┌────────────────────────┐
                                    │   History API (:8010)  │
                                    │   GET/POST/DELETE      │
                                    │   /history/{chat_id}   │
                                    └───────┬────────────────┘
                                            │
                    ┌───────────────────────┼───────────────────────┐
                    │                       │                       │
              read/write              read/write              read/write
                    │                       │                       │
             ┌──────┴───────┐    ┌──────────┴─────────┐   ┌───────┴────────┐
             │ Orchestrator │───►│ Football Agent     │   │ General Agent  │
             │   (:8001)    │───►│   (:8002)          │   │   (:8003)      │
             └──────────────┘    └────────────────────┘   └────────────────┘
                    ▲
                    │  A2A + metadata.chatId
             ┌──────┴──────┐
             │   Client    │
             └─────────────┘
```

## Setup

```bash
pip install -r requirements.txt
```

## Files

| File | Port | Description |
|---|---|---|
| `history_api.py` | 8010 | Shared in-memory history store (FastAPI) |
| `orchestrator.py` | 8001 | Routes to sub-agents, forwards chatId |
| `server_stream.py` | 8002 | Football agent (streaming, with history) |
| `server_message.py` | 8003 | General agent (non-streaming, with history) |
| `client.py` | – | CLI client that sends chatId |
| `history_client.py` | – | Async helper to talk to history API |
| `shared_history_ext.py` | – | Extension URI constant |

## Run

Start all four services, each in its own terminal:

```bash
python history_api.py
python server_stream.py
python server_message.py
python orchestrator.py
```

## Test

```bash
# Health check
curl http://localhost:8010/chats

# First message
python client.py --chat-id session-1 --text "Explain the offside rule"

# Follow-up (agents remember the context)
python client.py --chat-id session-1 --text "Can you give more details about that?"

# Switch topic (same session)
python client.py --chat-id session-1 --text "Now explain what JSON-RPC is"

# Check full history
curl http://localhost:8010/history/session-1 | python -m json.tool
```

## How it works

1. **Client** sends a message with `chatId` in metadata
2. **Orchestrator** reads history from the store, routes to the right sub-agent, forwards `chatId`
3. **Sub-agent** reads history, generates response, writes to store
4. **Orchestrator** writes the final answer to the store
5. All agents share the same conversation thread via `chatId`

The `chatId` is not an A2A concept – it's passed through `metadata` and the shared history store is declared as an A2A Extension in each agent's AgentCard.

## History API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/history/{chat_id}` | GET | Full message list (`?last=N` for last N) |
| `/history/{chat_id}` | POST | Append one message |
| `/history/{chat_id}` | DELETE | Clear history |
| `/chats` | GET | List all chat_ids |

## Extension in AgentCard

Each agent declares the shared-history extension:

```json
{
  "capabilities": {
    "extensions": [{
      "uri": "https://internal.company.com/extensions/shared-history/v1",
      "description": "Pass chatId in message metadata for persistent conversation history.",
      "required": false
    }]
  }
}
```

`required: false` means agents work fine without `chatId` – they just won't have history context.
