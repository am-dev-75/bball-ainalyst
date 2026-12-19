# Bball AInalyst user guide

This guide covers everything you can do in the app, in the order you will usually need it. Installation and a short
overview are in the [README](../README.md).

- [1. How it works in one minute](#1-how-it-works-in-one-minute)
- [2. Connect an AI model](#2-connect-an-ai-model)
- [3. Import a video](#3-import-a-video)
- [4. Analyse a part of it](#4-analyse-a-part-of-it)
- [5. The video page](#5-the-video-page)
- [6. Players](#6-players)
- [7. Teams](#7-teams)
- [8. Shots and events](#8-shots-and-events)
- [9. Court setup](#9-court-setup)
- [10. Correct the results](#10-correct-the-results)
- [11. Export](#11-export)
- [12. Long videos](#12-long-videos)
- [13. Settings, one by one](#13-settings-one-by-one)
- [14. Running a model on your own computer](#14-running-a-model-on-your-own-computer)
- [15. When something goes wrong](#15-when-something-goes-wrong)
- [16. How far to trust the numbers](#16-how-far-to-trust-the-numbers)
- [17. Questions](#17-questions)

## 1. How it works in one minute

The app splits the work in two.

- **On your computer**, for free: it follows the camera's movement, the ball's flight and every player between the
  frames the AI looks at, places everything on the court, finds shots and works out all statistics.
- **An AI model of your choice** looks at still frames, two per second by default. It says where the players and the
  ball are, which team each player is on and what they are doing; it reads jersey numbers, judges each shot and notes
  passes, rebounds, mistakes and good plays.

You pay the AI provider for the frames it looks at. Everything you do after the analysis (selecting players,
correcting results, setting up the court, exporting) costs nothing.

## 2. Connect an AI model

Open **Settings** (top right). There are four providers:

| Provider | Use it for | What to enter |
|---|---|---|
| Anthropic | Claude models | An API key, or nothing if `ANTHROPIC_API_KEY` is set or you signed in with `ant auth login` |
| OpenAI | GPT models | An API key, or nothing if `OPENAI_API_KEY` is set |
| AI gateway | OpenRouter, LiteLLM, a company gateway | Your key; OpenRouter's address is already filled in |
| Local server | Ollama, vLLM, LM Studio, llama.cpp, Strata and similar | The server address, usually ending in `/v1` |

For the provider you want:

1. Fill in the key (and the address, for a gateway or local server).
2. Press **Save, test and list models**. The list shows every model that accepts images, with its price when the
   server publishes one (USD per million tokens, input / output).
3. Choose a model in the list. *Coordinates used* switches by itself for model families that are known to use a
   0–1000 scale (Qwen, Gemini).
4. At the top, set **Analyse with** to this provider, and press **Save**.

The model must accept images. Cheap "flash" models work; larger ones place players more precisely and read numbers
more often. A good way to choose is to analyse the same 20 seconds with two models and compare.

Keys are saved in a file only your user account can read, never in the project folder, and the browser never sees
them again.

## 3. Import a video

On the start page, drop a video file on the box, press **Choose a video**, or type the path of a file on this computer
and press **Open**.

The app makes a working copy of the video. It does not change your file:

- a file opened by path stays where it is;
- a file you dropped or chose is uploaded to the app, and that upload is deleted once the copy is ready.

The copy is needed so that the browser shows exactly the frames the analysis reads: the same size, the same frame
numbers, starting at the same instant. Many videos would otherwise be shown wider or a few frames off (DVD and TV
recordings, phone videos with a varying frame rate), or not play at all in a browser (MPEG-2, some HEVC files).
Conversion takes about a minute per minute of video and the copy uses roughly 0.5 MB per second.

## 4. Analyse a part of it

Before the first analysis, the panel beside the video shows a **Cost estimate**:

1. Set **From** and **To** in seconds. **Use current position** copies the time the video is paused at. By default
   the whole video is chosen; for a first try, 20 to 60 seconds is plenty.
2. Press **Estimate cost**. This is free: nothing is sent to the AI.
3. Press **Analyse this part…**, check the range and the note on what is sent where, then **Start analysis**.

While it runs, a panel shows the stage, the number of requests and the cost so far. **Stop** ends it; what is done is
kept, and analysing again continues from there without paying again for finished requests.

To analyse again later (another part, another model, other settings) press **Analyse again** at the top.

## 5. The video page

![The video page after an analysis](images/video-page.jpg)

**On the video**

- Each player has a ring at his feet and a label with his id and, when read, his jersey number, in his team's colour.
- A white ring marks the ball, with a short trail behind it.
- Click a player to select him. Click anywhere else on the video to play or pause.
- **Player tags**, **Trails** and **Court lines** (bottom right) switch these layers on and off. *Court lines* draws
  the court over the video and only appears once the court is set up: it is the quickest way to see whether the
  court setup is right.

**Controls**

| Control | Keyboard | What it does |
|---|---|---|
| Play / Pause | Space | Plays or pauses |
| ‹ and › | ← and → | One frame back or forward; with Shift, one second |
| Speed | | 0.25× to 2× |
| Loop | L | Repeats the analysed part, or the whole video before an analysis |

**Timeline**: the bright band is the analysed part. Ticks mark shots (✓ made, ✕ missed, ? unclear) and events. Click
one to jump there; drag anywhere on the bar to scrub. As the video plays, the event or shot it just passed is
described under the picture for a few seconds.

**Court map** (beside the video): every player's estimated position, live, as a dot in his team's colour with the
number of his id (the dot of P7 shows 7). Click a dot to select the player. With
*Trails* on, selected players leave a two-second trail. The map needs the court to be set up (see
[Court setup](#9-court-setup)).

**Summary cards** under the timeline: length analysed, shots made, the score as the app counted it, passes,
rebounds, mistakes noted. The line below gives what the analysis cost, with a link to its log.

## 6. Players

The **Players** tab lists everyone found. Each button shows:

- the team colour;
- the player's label: an id (P1, P2…) followed by the jersey number when it could be read, for example `P7 #18`.
  A name you give a player replaces the id;
- his **grade**, a letter from A (best) to F for this clip.

Click a player to show his details; click again to hide them. Select several, or a whole team with **Select a whole
team**, to see them side by side in a comparison table.

A player's details:

| Block | Contents |
|---|---|
| Grade | The overall letter and its parts (shooting, shot arc, shooting form, shot selection, playmaking, rebounds and defence), each with a score and the reason for it. With little evidence a part stays near 70 (C-) and the grade is marked *provisional*. |
| Shooting | Points, field goals, twos, threes, free throws, effective FG%, points per shot, average distance, best streak, open and contested shots |
| Shot mechanics | Release and entry angle (with their spread), release and peak height, release speed, and form issues the AI saw. Needs the court set up and a clear view of the ball in the air. |
| Shots and positions | A shot chart, over a map of where the player spent his time |
| By zone and type | Shooting split by court zone and by kind of shot |
| Movement | Time on screen, distance, average and top speed, sprints (over 5 m/s) |
| With the ball | Touches, time with the ball, passes made and received, assists, turnovers |
| Rebounds and defence | Rebounds, steals, blocks, fouls, screens |
| Where the time went / What they were doing | Share of time per court zone and per action |
| Mistakes and good plays | What the AI noted, each with a time to jump to |

**Edit player** lets you name him, set his number or team, combine him with another player, or remove him (see
[Correct the results](#10-correct-the-results)).

**Write coaching report** asks the AI for a written report on this player: strengths, things to work on and drills.
It is a small extra request outside the spending limit. The report appears under the player's details, with links to
open it for printing or saving as PDF, or to download it. A correction or a new analysis deletes reports, because
they would describe old numbers, so write them last.

## 7. Teams

The **Teams** tab gives the same kind of figures per team: points, shooting splits, passes, assists, rebounds, steals,
blocks, turnovers, fouls, mistakes and good plays, time with the ball, distance run and the top scorer.

Click a team to show or hide it. With one team shown you also get its shooting by zone; with both shown they are
compared side by side.

Team figures add up the team's players, so a shot with no known shooter counts for neither team. Fix that in the
**Shots** tab, and a wrong team in **Edit player**. The tab is not shown for solo shooting sessions.

## 8. Shots and events

**Shots** lists every shot attempt with its time, shooter, result, type, zone, distance, release and entry angle, and
what the AI saw. Click a time to watch it. You can change the shooter and the result, or press **Not a shot** to
remove it. Two tags may appear:

- **check**: the AI and the measured ball path disagree on the result. Watch it and set it yourself.
- **not checked**: the AI could not be asked about this shot; the result comes from the ball path alone.

**Events** lists passes, rebounds, steals, blocks, turnovers, fouls, screens, mistakes and good plays, with who was
involved and a short description. Events marked *measured* come from the app's own measurements (for example a flat
shot arc) rather than from the AI.

## 9. Court setup

The app needs to know where the court is in the picture to give positions, distances, speeds, zones, three-pointers
and shot angles. The AI tries to find it during the analysis. When it cannot, the page says *The court position is
unknown*; you can also correct it when **Court lines** does not sit on the real lines.

![The Court setup tab: the fit, the court type, the rim buttons and the points placed so far (green)](images/court-setup.jpg)

Open the **Court setup** tab, then:

1. **Court type**: FIBA (the default), FIBA before 2010, NBA, NCAA or US high school.
2. **Rims**: press **Left rim** or **Right rim**, click the centre of the ring in the video, then its left or right
   edge. Mark the rims you can see. "Left" and "right" are as seen on screen.
3. **Floor points**: click a dot on the court drawing, then the same spot on the floor in the video. The bottom edge of
   the drawing is the sideline nearest the camera. A placed dot turns green; click it again to place it again, or
   drag a point in the video to correct it.
4. Press **Apply**.

Tips for a good fit:

- The rim and at least three floor points are the minimum; five or six make it steadier.
- Spread the points out: both ends of the free-throw line, a corner, the top of the three-point arc, the centre
  circle. Points close together, or all on one line, fit badly.
- Click where the lines cross, on the floor, not on players' feet or shadows.
- Pause on a frame where the camera is still. Points from different frames are fine if the camera does not cut away
  in between.

The status line then says *Calibrated: good / fair / rough fit* with the average error in pixels. Switch on **Court
lines** and play a few seconds: the drawn lines should stay on the real ones as the camera moves.

**Undo changes** goes back to the points as they were, **Use automatic** returns to what the AI found, and **Clear
points** starts again. Statistics update at once. If you moved a rim, analyse again so that shots are judged at the
right rim; requests that did not change are free.

## 10. Correct the results

Every correction is applied at once and costs nothing. Corrections are kept with the video and applied again after
a new analysis, as long as it finds the same players and shots; a different model or other settings can number the
players differently, so check player corrections after such a run.

| To fix | Do this |
|---|---|
| One player split in two (two ids for the same person) | **Edit player** on one of them, then *Combine with* the other |
| A referee, coach or spectator taken for a player | **Edit player**, then *Not a player: remove from the analysis* |
| Wrong team or missing number | **Edit player**, then set *Team* or *Number* |
| A name instead of P7 | **Edit player**, then *Name* |
| Wrong shooter or result | **Shots** tab, change the shooter or the result |
| Something that was not a shot | **Shots** tab, **Not a shot** |
| A misplaced rim | The warning above the tabs offers **Use the suggested rim** (where the ball's flights point) or **Mark it myself** |
| Court lines off the real ones | [Court setup](#9-court-setup) |

**Undo all player edits** (in the Edit player dialog) removes every name, number, merge and removal at once.

## 11. Export

At the top of an analysed video:

- **Export CSV**: one row per player with his statistics, for a spreadsheet.
- **Export JSON**: all results (players, positions, shots, events, statistics), for other programs.
- **Export video**: an MP4 of the analysed part with graphics drawn in. Choose player tags and rings, ball and movement
  trails, a court map in the corner, score and shot captions, and court lines. Players you have selected are
  highlighted. It is made on your computer and costs nothing; a link to download it appears when it is ready. A
  correction or a new analysis deletes it, as it would show old results.

Coaching reports have their own print and download links (see [Players](#6-players)).

## 12. Long videos

The app is built to analyse games of an hour or more without watching over it.

- **It keeps going.** A request the AI keeps failing on is tried again, then left out; the analysis goes on without
  it. Only many failures in a row stop the run.
- **It waits out outages.** When the provider is down, overloaded or asks to slow down, the page says *Waiting for the
  service*, and the analysis pauses, with longer pauses each time, and sends fewer requests at once until the service
  answers again. After 30 minutes without answers it stops.
- **It resumes.** The local work is saved piece by piece, and every AI answer is cached. If you stop it, the app is
  closed, it crashes or the computer restarts, the analysis continues from where it was: by itself at the next start
  of the app, or when you press **Analyse** again. Finished requests are not paid for twice.
- **It keeps the computer awake** while a job runs.
- **Parts left out** are listed above the tabs, with their times and the last error. **Try the missing parts again**
  asks the AI only for those.
- **Logs**: every analysis writes a plain text log of its stages, retries, waits and parts left out. The cost line
  links to it (*log*), and so does an error message (*What happened (log)*). API keys never appear in it.

Set a **spending limit** in Settings before a long run: the analysis stops when it is reached.

## 13. Settings, one by one

**For each provider**

| Setting | What it does |
|---|---|
| API key | Saved for this provider only. Leave empty to keep the saved one; tick *Remove saved key* to delete it. |
| Model | The model to use. Choose it in the list after **Save, test and list models**, or type its name. |
| Server address | Where requests go. For a local server, usually `http://localhost:PORT/v1`. Anthropic and OpenAI can also be pointed at a gateway here. |
| Coordinates used | How the model gives positions: *Pixels*, or *0–1000* (Qwen and Gemini models). If every box sits in the wrong place, this is the first thing to change. |
| Parallel requests | Requests sent at once. More is faster; lower it if the provider complains about rate limits. A local server usually wants 1. |
| Reasoning | How long the model may think before answering. *Automatic* lets each step choose; *Low* caps it; *Off* asks for none, where the model allows it. Less thinking is cheaper and much faster, but may be less careful. Changing it does not reuse answers given with the old setting. |

**Analysis**

| Setting | Default | What it does |
|---|---|---|
| Frames sent per second | 2 | How often the AI looks. More follows fast play better, and costs proportionally more. |
| Frames per request | 6 | Frames in one request. Fewer means shorter answers, which some models need (see [errors](#15-when-something-goes-wrong)). |
| Frame size (long edge, px) | 1280 | Larger frames help with players far from the camera and with jersey numbers, and cost more. |
| Spending limit per run (USD) | 3 | The analysis stops when it is reached. 0 means no limit. It needs a known model price; requests already under way can slightly exceed it. |

Prices are built in for Anthropic and OpenAI and read from OpenRouter. For other models the cost is unknown unless you
add the price by hand under `prices` in the settings file, as `"model-name": [input, output]` in USD per million
tokens.

## 14. Running a model on your own computer

A local server costs nothing per request and keeps the frames on your computer. What limits it is speed: a model
writes most of its answer while it thinks, and an analysis asks for a lot of writing (several hundred thousand
tokens per minute of video with reasoning on). At 20 tokens per second that is hours per minute of video.

To make it practical:

1. Use a model that accepts images and gives bounding boxes. Qwen vision models are a good start; set *Coordinates used*
   to *0–1000* for them.
2. Set **Reasoning** to *Off*, or *Low* if boxes come out worse. The app sends the switch that Ollama, vLLM,
   LM Studio, llama.cpp and SGLang understand; check in the log that the number of tokens drops.
3. Set **Parallel requests** to 1 unless your server handles several at once.
4. Try 15 to 20 seconds first and look at the time it took and how well players are boxed, before a whole game.

A model that fits entirely in your graphics card's memory is much faster than a larger one spread over memory and
disk. Requests to a local server may take up to 30 minutes each before the app gives up.

## 15. When something goes wrong

| Message | What it means | What to do |
|---|---|---|
| *rejected the API key* | The key is wrong or expired | Paste it again in Settings |
| *does not know the model* | The model name is wrong for this provider | Choose it from the list in Settings |
| *quota used up* | The account has no credit left | Add credit at the provider |
| *Waiting for the service* | The provider is down or busy | Nothing: the analysis continues when it answers |
| *was unavailable for 30 minutes* | A long outage | Analyse again later; finished work is kept |
| *Stopped at the $… spending limit* | The limit in Settings was reached | Raise it, or analyse a shorter part |
| *The reply was cut off at the token limit* | The model had too much to write | Lower *Frames per request*, or set *Reasoning* to *Low* |
| *The model returned an unusable answer twice* | The model's answer did not follow the required format | Try again; if it keeps happening, change model |
| *Model output became abnormal* (from Alibaba via OpenRouter) | The host broke off the answer | The app asks again by itself; a few are normal |
| *Stopped after N requests in a row failed* | The provider keeps failing | Read the log; try later or another model |
| *N parts were not analysed* | Some requests kept failing | **Try the missing parts again** |
| *did not finish an answer within …* | A request took too long | For a local server: fewer frames per request, less reasoning |
| *Could not reach …* | The address is wrong or the server is not running | Check the server and the address (usually ending in `/v1`) |

Other things you may see:

- **Boxes in the wrong place everywhere**: change *Coordinates used* in Settings, then analyse again.
- **The court position is unknown**: set up the court yourself ([Court setup](#9-court-setup)).
- **The shots may be wrong** (a warning about the rim): the ball's flights point at another spot. Use the suggested rim
  or mark it yourself.
- **This court setup looks wrong**: the fit gives impossible player heights, or too few points were read. Check the
  court type and the points.
- **This video was updated**: a newer version of the app converted the video again so it matches the analysis
  exactly. Its old results and court points were removed; analyse it again.

The log of each analysis (linked from the cost line) shows every retry, wait and failure.

## 16. How far to trust the numbers

- The AI looks at two frames per second by default; what happens in between is followed locally. Very fast play can
  be missed: raise *Frames sent per second*.
- **Who is who.** A player keeps his id by where he was last seen and by his jersey number when it can be read; the
  AI's own guess only decides close calls, because it often mixes up team-mates in the same kit. Crowded play and
  players leaving the picture for long can still split one player in two or swap two. Combine players to repair it.
- Positions, distances, speeds, zones and three-pointers need the court set up. Without it they stay empty rather than
  guessed.
- Shot angles come from the ball's path seen by one camera, assuming it flies in the plane from shooter to rim. Arcs
  that do not behave like gravity are discarded.
- Event detection (passes, rebounds, mistakes) is the AI's reading of short stretches of video. Expect some to be
  missed or wrong; check the important ones.
- Grades are this app's own formulas, not a standard. Every part shows its reason, and with little evidence it stays
  near 70.

## 17. Questions

**Is my video sent anywhere?** No. Only still frames of the part you analyse are sent, to the provider you chose.
With a local server nothing leaves your computer. Get any consent you need from the people filmed, especially minors.

**Where are my videos and results?** In the app's data folder, one folder per video (see the README). Deleting a video
in the app deletes its folder, never your original file.

**Does analysing again cost the same again?** Only for what changed. Answers are cached, so the same part with the same
model and settings is free. A different model, frame rate, frame size or reasoning setting asks again.

**Why does the app make a copy of my video?** So the browser and the analysis see exactly the same frames. See
[Import a video](#3-import-a-video).

**Can it analyse a solo shooting session?** Yes. With one player the app shows shooting and form figures and leaves
out team play.

**Which model should I use?** Start with a cheap model on a short part, look at the boxes and the shots, then try a
stronger one on the same part. Use the cost estimate to compare.
