# Bball AInalyst

Turns a basketball video into player tracking, a live court map, shots, key moments, grades and detailed
stats for the players you select. It runs on Linux, macOS and Windows as a local program with its interface in your browser.

The looking is done by an AI model **you** choose: Anthropic, OpenAI, or any OpenAI-compatible server
(Ollama, vLLM, LM Studio, LiteLLM, OpenRouter, a company gateway). No model is bundled or downloaded.
Camera motion, ball flight, court geometry and all statistics are calculated on your computer.

## Run it

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then in this folder:

```bash
uv run bball-ainalyst
```

It opens <http://localhost:8321>. `--port` and `--no-browser` are available. ffmpeg comes with the dependencies.

To look around without a key or any cost, run the demo: a computer-drawn game with a stand-in for the AI.
It shows the interface, not real accuracy.

```bash
uv run python tests/demo.py
```

## Connect an AI provider

Open **Settings**, choose the provider, fill it in, and press **Save, test and list models**.

| Provider | What to enter |
|---|---|
| Anthropic | An API key. Or leave it empty and use `ANTHROPIC_API_KEY` or an `ant auth login` sign-in. |
| OpenAI | An API key. Or leave it empty and use `OPENAI_API_KEY`. |
| AI gateway | Your key and the gateway's address. OpenRouter's is already filled in. |
| Local server | The server address, usually ending in `/v1`, and a model that accepts images. A key only if your server asks for one. |

The last two also read their key from `BBALL_API_KEY`.

*Coordinates used*: most models answer in pixels. Qwen-VL and Gemini models often use a 0–1000 scale; switch if boxes are
clearly misplaced. Anthropic and OpenAI can also be pointed at a gateway with *Server address*.

*Reasoning*: how long the model may think before answering. *Automatic* lets each step choose; *Low* caps it; *Off*
asks for none where the model allows it. Thinking is most of what a model writes, so on a local server, where output
speed is the limit, *Low* or *Off* can make an analysis several times faster, at some cost in care. On a local server
the setting is sent as `reasoning_effort` and, for *Off*, also as `think: false` (Ollama) and
`chat_template_kwargs.enable_thinking: false` (Qwen-style models under vLLM, SGLang or llama.cpp). A server that
refuses these is asked again without them. Changing it does not reuse answers given with the old setting.

Saved keys go in a settings file in your user configuration folder (readable only by you on Linux and macOS), never in this project, and are
not shown again in the browser.

## Use it

1. Drop in a video, or open it by path. Your original file is never changed.
2. Beside the video, choose a range (start with 20 to 60 seconds) and press **Estimate cost**. This is free and sends nothing to
   the provider. Then press **Analyse this part**.
3. Select players by clicking them in the video, on the map or in the list. Select several to compare them, or a
   whole team with one click. Each player is shown by an id (P1, P2…) followed by the jersey number when it was read;
   the letter beside him in the list is his grade. The **Teams** tab gives the same figures per team, for one team or
   both side by side.
4. Correct what is wrong: rename, merge or remove players, change a shooter or result. Statistics update at once, at no cost.
5. If the court lines do not sit on the real ones, open **Court setup**, mark the rim and a few floor points, and apply.
6. Export CSV or JSON, or press **Export video** for an MP4 with the tags, trails, court map and captions drawn in.
   A coaching report has its own links to print it, save it as PDF or download it. Corrections and new analyses delete
   reports, so write them last.

Space, or a click on the video away from the players, plays and pauses; arrow keys step one frame, with Shift one second. **Loop** (or L) repeats the
analysed part, or the whole video before an analysis.

## Where files are kept

Each video gets a folder with a converted copy (`proxy.mp4`) and its results. An uploaded original is removed after conversion;
a file opened by path stays where it is. Deleting a video in the app deletes its folder.

| System | Folder |
|---|---|
| Linux | `~/.local/share/bball-ainalyst/projects` |
| macOS | `~/Library/Application Support/bball-ainalyst/projects` |
| Windows | `%LOCALAPPDATA%\bball-ainalyst\projects` |

To use another place for all the app's data, settings and saved keys included, set `BBALL_DATA_DIR`.

## Cost and privacy

- **Still frames of the chosen range, with the people in it, are sent to the provider you selected.** Get the consent you need,
  especially for minors, or use a local server. The video file itself and the results stay on your computer.
- Cost is estimated before you start, and a run stops at the spending limit in Settings (3 USD by default). Requests already
  under way can slightly exceed it. Prices are built in for Anthropic and OpenAI and read from
  OpenRouter's model list. The limit does not work for models whose price is unknown; add those under `prices` in the settings file
  as `"model": [input, output]` in USD per million tokens. A coaching report is a separate small request outside that limit.
- Answers are cached: repeating the same analysis, or continuing a stopped one, does not pay again for finished requests.
- Long videos: the local work is saved piece by piece in the video's `work` folder, so a run that stops continues
  from the last piece done. If the app is closed, crashes or the computer restarts during an analysis, it resumes
  by itself at the next start. While a job runs, the computer is kept from going to sleep.
- A request the service keeps failing on is asked again, then the analysis goes on without it. The page lists the
  parts not analysed, with a button to try them again; many failures in a row stop the run instead.
- When the service cannot be reached, is overloaded or asks to slow down, the analysis waits, with longer pauses each
  time, and sends fewer requests at once until it answers again. After 30 minutes without answers it stops; finished
  requests are cached, so starting it again continues from there.
- Videos are converted to square pixels, with the picture starting at time 0, so the browser shows exactly the
  frame the analysis reads. DVD and TV recordings (720x576 or 720x480 shown 16:9 or 4:3) need this. Videos imported
  by older versions are converted again at the next start; their results and court points are cleared.
- Each analysis writes a plain text log in the video's `logs` folder: stages, retries, waits and parts left out. The
  page links to it. API keys never appear in it.

## How far to trust it

- The AI looks at 2 frames per second by default; motion in between is followed locally. Raise *Frames sent per second* for fast play.
- A player keeps his id by where he was last seen and by his jersey number when it can be read; the AI's own guess of
  who is who only decides close calls, as it often mixes up team-mates in the same kit. Crowded play and players
  leaving the view for long can still split one player in two or swap two. Merge players to repair this.
- Positions, distances and speeds need a visible court and rim. Without them those numbers stay empty instead of being guessed.
- Shot angles come from the ball's path in a single camera, assuming it flies in the plane from shooter to rim. Arcs that do
  not behave like gravity are discarded.
- Shots marked **check** are ones where the AI and the measured ball path disagree.
- Grades are this app's own formulas (`grading.py`), not a standard. Every part shows its reason, and with little evidence it stays near 70.

## Development

```bash
uv run pytest
```

The tests render a small game with known answers and run the whole app against local servers that imitate the Anthropic and
OpenAI wire formats. They take several minutes and never contact a real provider.

To add a provider, subclass `InferenceProvider` in `src/bball_ainalyst/providers/base.py` (two methods: `infer`, which takes
images, a prompt and a JSON schema and returns JSON, and `list_models`), then register it in `providers/__init__.py` and add
an entry to `DEFAULTS` in `config.py`.
## Author
Andrea Marson
<am.dev.75@gmail.com>
https://andreamarson.com

## License

Copyright 2026 Andrea Marson. Licensed under the [Apache License, Version 2.0](LICENSE): you may use, change and
distribute this software, also commercially, as long as you keep the copyright and license notices and the
[NOTICE](NOTICE) file, and state the files you changed. It comes without any warranty.
