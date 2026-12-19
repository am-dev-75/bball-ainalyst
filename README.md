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

The last two also read their key from `BBALL_API_KEY`. Saved keys go in a settings file in your user configuration
folder (readable only by you on Linux and macOS), never in this project, and are not shown again in the browser.
Every setting is explained in the [user guide](docs/user-guide.md#13-settings-one-by-one).

## Use it

1. Drop in a video, or open it by path. Your original file is never changed.
2. Beside the video, choose a range and press **Estimate cost** (free), then **Analyse this part**.
3. Click players in the video, on the map or in the list to see their statistics; compare players or teams.
4. Correct what is wrong (players, shooters, results, the court): statistics update at once, at no cost.
5. Export CSV or JSON, a video with the graphics drawn in, or a coaching report.

**The [user guide](docs/user-guide.md) explains every screen, setting and message**, how to set up the court, how to
run a model on your own computer, and what to do when something goes wrong.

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

## Long videos

Analyses of a whole game survive failed requests, service outages, crashes and restarts, keep the computer awake, and
write a log of what happened. See [Long videos](docs/user-guide.md#12-long-videos) in the user guide.

## How far to trust it

The AI looks at two frames per second, players can be mixed up in crowded play, and positions need a visible court.
Every number the app cannot measure is left empty rather than guessed. Details in
[How far to trust the numbers](docs/user-guide.md#16-how-far-to-trust-the-numbers).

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
