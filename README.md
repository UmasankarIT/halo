# Halo

A floating, always-on-top AI orb for your desktop that does two jobs at once:

1. **Model-launch scout** — continuously watches official feeds, GitHub releases and the
   Hugging Face hub for new model launches from **Google/Gemini, Ollama, NVIDIA,
   Hugging Face, OpenAI and Anthropic** across LLM, vision, speech, embedding and
   multimodal modalities. A major launch pulses the orb, plays a wake chime and shows a
   desktop notification.
2. **Live assistant** — click the orb for a glassmorphic panel with:
   - **Groq voice** — mic capture with VAD, Whisper speech-to-text, Groq chat with
     tools, and Orpheus text-to-speech (turn-based, with barge-in).
   - **Streaming text chat** — a LangGraph agent with tool access and persistent
     conversation memory in SQLite.

Built with **PySide6**, **qasync**, **LangChain / LangGraph**, **groq / langchain-groq** and
**sounddevice**.

---

## Features

- 64 px circular orb pinned to the bottom-right corner (24 px margin), draggable with
  corner snapping.
- Animated states: `IDLE` (breathing glow), `ALERT` (expanding urgent rings + unread
  badge + chime), `LISTENING` (mic-reactive ring), `SPEAKING` (waveform pulse).
- System tray menu: open assistant, scan now, mute alarm, quit.
- Glass panel above the orb: Live Voice / Text Chat toggle, Scan Now, alarm toggle,
  launch pills, transcript feed, streaming markdown chat.
- Scout LangGraph (`fetch → dedupe → classify → save → alert`) with Pydantic structured
  output and a heuristic fallback when no API key is present.
- SQLite dedupe (`seen_releases`) and release storage (`releases`) with WAL mode.
- Shared tools for voice and text: search releases, get details, fetch a public URL,
  trigger a live scan.
- Telegram push notification for urgent launches (optional).
- Alarms and scanning keep working without a Groq key (monitor-only mode).

---

## Requirements

- Python **3.11+**
- [uv](https://docs.astral.sh/uv/) for environment management
- A microphone and speaker for Live voice
- A Groq API key for voice, chat and LLM classification
  (<https://console.groq.com/keys>). Voice output also needs accepting the Orpheus model
  terms once at <https://console.groq.com/playground?model=canopylabs%2Forpheus-v1-english>.

Linux audio note: if `sounddevice` reports PortAudio errors, install
`libportaudio2`/`portaudio19-dev`. Windows wheels bundle PortAudio.

---

## Install

```bash
git clone <this-folder> halo
cd halo
uv sync
copy .env.example .env      # Windows
# cp .env.example .env      # macOS / Linux
```

Edit `.env` and set at least:

```dotenv
GROQ_API_KEY=your_key_here
```

Run:

```bash
uv run halo
# or
uv run python -m halo
```

Optional: add `GITHUB_TOKEN` to use the GitHub REST API; without a token the app reads
release Atom feeds, which avoid API rate limits. Set `HF_TOKEN` for authenticated
Hugging Face hub requests.

### Voice models

Groq has no realtime speech-to-speech WebSocket, so voice runs as a turn-based loop:
mic (VAD) -> `STT_MODEL` (`whisper-large-v3-turbo`) -> `CHAT_MODEL` (`openai/gpt-oss-20b`)
with release tools -> `TTS_MODEL` (`canopylabs/orpheus-v1-english`) spoken with
`TTS_VOICE` (`troy`). You can also type in the Live Voice tab's input box to get a spoken reply.

---

## Configuration (`.env`)

| Variable | Default | Purpose |
| --- | --- | --- |
| `GROQ_API_KEY` | — | Groq chat, voice (STT/LLM/TTS), structured classification |
| `CHAT_MODEL` | `openai/gpt-oss-20b` | LangGraph text agent and voice replies |
| `CLASSIFIER_MODEL` | `openai/gpt-oss-20b` | Release classifier (JSON schema structured output) |
| `STT_MODEL` | `whisper-large-v3-turbo` | Voice speech-to-text |
| `TTS_MODEL` | `canopylabs/orpheus-v1-english` | Voice text-to-speech |
| `TTS_VOICE` | `troy` | Orpheus voice name |
| `SCAN_INTERVAL_MINUTES` | `30` | Background scan cadence |
| `SCAN_ON_STARTUP` | `true` | Scan immediately on launch |
| `MAX_ITEMS_PER_SCAN` | `30` | New items sent to the classifier per scan |
| `CLASSIFIER_BATCH_SIZE` | `5` | Items per structured-output call |
| `URGENCY_THRESHOLD` | `7` | Minimum urgency that wakes the orb |
| `REQUEST_TIMEOUT_SECONDS` | `20` | HTTP timeout per source |
| `GITHUB_TOKEN` | — | Optional; switches GitHub sources from Atom feeds to the REST API |
| `HF_TOKEN` | — | Hugging Face API auth |
| `ALARM_SOUND` | `true` | Start with the chime enabled |
| `TELEGRAM_BOT_TOKEN` / `TELEGRAM_CHAT_ID` | — | Optional urgent-launch push |
| `DATA_DIR` | `./data` | SQLite + chime cache location |
| `LOG_LEVEL` | `INFO` | Logging level |

Default monitored sources are defined in `src/halo/config.py`
(`DEFAULT_RSS_FEEDS`, `DEFAULT_GITHUB_SOURCES`) and can be overridden through
`RSS_FEEDS` / `GITHUB_SOURCES` JSON env values or by editing the file.

---

## How it works

```text
                    ┌──────────────────────────────────────────────┐
   RSS / GitHub /   │  Scout LangGraph                             │
   Hugging Face ───▶│  fetch_sources                               │
                    │     ↓                                        │
                    │  deduplicate  ──(nothing new)──▶ END         │
                    │     ↓                                        │
                    │  classify_releases (Groq structured output)  │
                    │     ↓                                        │
                    │  save_releases (SQLite)                      │
                    │     ↓                                        │
                    │  route_alerts ──(urgent)──▶ trigger_orb_wakeup│
                    └──────────────────────────────────────────────┘
                                       │
                    Qt signals: orb ALERT + chime + tray toast + Telegram
                                       │
             ┌─────────────────────────┴─────────────────────────┐
             │                                                   │
   Groq voice loop (mic -> Whisper STT -> LLM -> TTS)   LangGraph text agent
   tools → SQLite + URL fetch                           tools + AsyncSqliteSaver
             │                                                   │
             └────────────── glass popover UI ───────────────────┘
```

### Scout graph (`scout_graph.py`)

- **State:** `raw_items`, `novel_items`, `classified_releases`, `urgent_alerts`, `errors`.
- **fetch_sources** pulls RSS/Atom, GitHub releases and newly created Hugging Face models
  concurrently. Per-source failures become state errors, never fatal.
- **deduplicate** checks `seen_releases` and caps work per scan.
- **classify_releases** uses `ChatGoogleGenerativeAI.with_structured_output(ReleaseBatch)`
  to produce provider, model name, modality, launch flag, urgency, summary and specs.
  Without a key (or if a batch fails), a keyword/heuristic classifier fills in.
- **save_releases** inserts only actual launches, uniquely keyed by
  provider + model + modality, and marks every novel raw item as seen.
- **route_alerts** wakes the orb only when a saved release meets `URGENCY_THRESHOLD`.

### Text chat (`chat_graph.py`)

`StateGraph` with an assistant node, `ToolNode` and `tools_condition`. Tokens are streamed
with `stream_mode="messages"`. Conversation memory uses `AsyncSqliteSaver` in
`data/chat_memory.db`. A transient `focus` field injects the currently selected release
into the system prompt.

### Live voice (`live_voice.py`)

`client.aio.live.connect(...)` with audio responses, input/output transcription and four
function declarations. Microphone audio is captured at 16 kHz and streamed in 40 ms
chunks; 24 kHz PCM replies are queued to a PortAudio output callback. On
`server_content.interrupted`, playback is flushed immediately for barge-in. Tool calls
are executed against the same SQLite-backed tools as the text agent.

### Tools (`tools.py`)

| Tool | Description |
| --- | --- |
| `search_saved_releases(query, modality, provider)` | Search stored launches |
| `get_release_details(release_id)` | Full record for one release |
| `fetch_live_url_content(url)` | Readable text from a public URL (SSRF-guarded) |
| `trigger_manual_scan()` | Wake the background scout immediately |

---

## Project layout

```text
halo/
├── pyproject.toml
├── .env.example
├── README.md
└── src/halo/
    ├── __init__.py
    ├── __main__.py
    ├── config.py          # settings, default feeds
    ├── schemas.py         # release models + graph states
    ├── db.py              # async SQLite storage / dedupe
    ├── fetchers.py        # RSS, GitHub, Hugging Face, URL reader
    ├── tools.py           # shared LangChain tools + scan controller
    ├── scout_graph.py     # monitoring StateGraph + runner
    ├── chat_graph.py      # streaming chat StateGraph
    ├── live_voice.py      # Groq STT/LLM/TTS voice loop + tool handler
    ├── ui/
    │   ├── __init__.py
    │   ├── orb_widget.py  # animated orb + tray
    │   └── popover_panel.py
    └── main.py            # qasync bridge / controller
```

Runtime state lives in `data/`:

- `agent.db` — `releases` + `seen_releases`
- `chat_memory.db` — LangGraph checkpoints

Delete these to reset (you will be re-alerted on existing items).

---

## Using the orb

- **Click** the orb to open/close the panel. **Drag** to move; it snaps back near the
  bottom-right corner.
- **Scan Now** queues an immediate scan. The scout loop also runs every
  `SCAN_INTERVAL_MINUTES`.
- **Launch pills** show provider, model and modality; click one to focus the conversation
  on that release (voice gets extra context; chat pre-fills a question).
- **Live Voice** → *Start Live Session*, allow microphone access, then just talk. Speak
  while Scout is talking to interrupt it. *End Live Session* stops the mic and audio.
- **Text Chat** streams markdown answers with persistent memory. Ask things like
  “What multimodal models launched this week?” or “Compare the latest NVIDIA release
  with the newest Gemma.”
- **Alarm** toggles the chime / desktop alerts; the tray has the same switch.
- **Escape** or **–** closes the panel.

---

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `Voice needs GROQ_API_KEY` | Add the key to `.env` and restart |
| `model_terms_required` for Orpheus | Open `https://console.groq.com/playground?model=canopylabs%2Forpheus-v1-english` and click Accept (org admin) |
| Microphone unavailable / Remote Desktop | RDP audio redirection is playback-only by default; type in the Live Voice text box for spoken replies, or reconnect RDP with "Record from this computer" enabled |
| Playback is silent | Check output device, Windows volume, and `TTS_VOICE` |
| GitHub scans return 403/429 | Remove an invalid or rate-limited `GITHUB_TOKEN`; unset it to use Atom feeds |
| Too many Hugging Face noise alerts | Lower `hf_new_models_limit` or disable `hf_new_models_enabled`; classifier urgency filters alerts |
| Chat says it needs a key | Text chat is disabled without `GROQ_API_KEY`; monitoring still works |
| Orb hidden behind fullscreen app | `WindowStaysOnTopHint` cannot cover exclusive fullscreen; exit fullscreen |
| Tray icon missing | Some Linux desktops need an AppIndicator extension; the orb still works |

**Monitor-only mode:** without an API key the orb still fetches sources, deduplicates,
heuristic-classifies, stores releases and alerts on keyword-matched launches.

---

## Development

```bash
uv sync
uv run python -m compileall -q src
uv run ruff check src        # if ruff is installed via the dev group
uv run pytest                # no test suite yet, placeholder
```

Notes:

- Network calls are all async (`httpx`), and all UI work stays on the qasync loop, so the
  orb animations remain smooth while scans and voice turns run.
- `fetch_live_url_content` refuses localhost/private IPs and only accepts http(s).
- The scout caps per-scan work and uses batched JSON-schema structured output to limit token usage.
- Model names are configuration values in `.env` rather than hard-coded assumptions.
