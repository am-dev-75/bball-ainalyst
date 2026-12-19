// Copyright 2026 Andrea Marson
// SPDX-License-Identifier: Apache-2.0
import {api, clock, dialog, guard, h, toast} from './lib.js'
import {$, state, title} from './state.js'
import {renderBelow} from './panels.js'
import {buildView} from './view.js'
import {estimateText, fetchEstimate, rangeFields} from './estimate.js'

let pollTimer = null

addEventListener('hashchange', route)
async function route() {
  clearTimeout(pollTimer)
  state.view?.stop()
  state.view = null
  const id = location.hash.slice(1)
  try { id ? await openProject(id) : await home() } catch (e) { toast(e.message); if (id) location.hash = '' }
}
const settingsButton = () => h('button', {tip: 'AI provider, model, API key, spending limit and how the video is sampled', onclick: guard(openSettings)}, 'Settings')

// ---------- home ----------
async function home() {
  state.project = null
  $('top').replaceChildren(h('h1', {class: 'grow'}, 'Bball AInalyst'), settingsButton())
  const list = h('div'), file = h('input', {type: 'file', accept: 'video/*,.mkv,.mts,.ts', hidden: true, onchange: () => file.files[0] && upload(file.files[0])})
  const path = h('input', {class: 'grow', placeholder: '/path/to/video.mp4', 'aria-label': 'Path of a video on this computer'})
  const drop = h('div', {class: 'drop'}, h('h2', {}, 'Drop a game or training video here'),
    h('p', {class: 'muted'}, 'It is converted and stored on this computer. Nothing is sent anywhere until you start an analysis.'),
    h('button', {class: 'primary', tip: 'Pick a video file on this computer. A working copy is made; the original is not changed.', onclick: () => file.click()}, 'Choose a video'), file)
  drop.ondragover = e => { e.preventDefault(); drop.classList.add('over') }
  drop.ondragleave = () => drop.classList.remove('over')
  drop.ondrop = e => { e.preventDefault(); drop.classList.remove('over'); e.dataTransfer.files[0] && upload(e.dataTransfer.files[0]) }
  $('main').replaceChildren(h('div', {class: 'home'}, drop,
    h('form', {class: 'row', onsubmit: guard(async e => { e.preventDefault(); location.hash = (await api('POST', '/projects/open', {path: path.value})).id })},
      h('span', {class: 'muted'}, 'Or open a file by path'), path, h('button', {tip: 'Open the video at the path written on the left'}, 'Open')),
    h('section', {class: 'panel'}, h('h2', {}, 'Videos'), list)))
  const projects = await api('GET', '/projects')
  if (!projects.length) list.append(h('p', {class: 'muted', style: 'margin-top:8px'}, 'No videos yet.'))
  for (const p of projects) list.append(h('div', {class: 'project'},
    h('button', {class: 'open', tip: 'Open this video and its analysis', onclick: () => location.hash = p.id}, h('b', {}, p.name), h('div', {class: 'muted small'},
      `${p.video ? clock(p.video.duration) : p.job?.error ? 'could not be read' : 'preparing'} · ${p.analysed ? 'analysed' : 'not analysed'} · ${new Date(p.created * 1000).toLocaleDateString()}`)),
    h('button', {class: 'quiet', 'aria-label': `Delete ${p.name}`, tip: 'Remove this video and its analysis from the app. Your original file is kept.', onclick: guard(async () => {
      if (confirm(`Delete "${p.name}" and its analysis from the app? Your original video file is not touched.`)) { await api('DELETE', `/projects/${p.id}`); home() }
    })}, 'Delete')))
}

function upload(file) {
  const bar = h('progress', {max: 1, value: 0})
  dialog(h('div', {class: 'stack'}, h('h2', {}, `Importing ${file.name}`), bar))
  const x = new XMLHttpRequest()
  x.open('POST', `/api/projects/upload?name=${encodeURIComponent(file.name)}`)
  x.upload.onprogress = e => bar.value = e.loaded / e.total
  x.onloadend = () => {
    $('dialog').close()
    if (x.status === 200) location.hash = JSON.parse(x.responseText).id
    else toast('The import failed.')
  }
  x.send(file)
}

// ---------- settings ----------
async function openSettings() {
  const cfg = await api('GET', '/settings')
  const active = h('select', {}, cfg.providers.map(p => h('option', {value: p.id, selected: p.id === cfg.active}, p.name)))
  const readers = []
  const blocks = cfg.providers.map(p => {
    const compatible = p.kind === 'openai_compatible', keyless = compatible && p.id !== 'gateway', models = h('select', {size: '7', 'aria-label': 'Available models', onchange: () => { model.value = models.value; suit() }})
    const filter = h('input', {type: 'search', placeholder: 'Filter the list, for example qwen', oninput: () => fill()})
    const status = h('p', {class: 'small', 'aria-live': 'polite', hidden: true})
    const picker = h('div', {class: 'stack', hidden: true}, h('label', {}, 'Available models (USD per million tokens: input / output)', filter, models))
    let found = []
    const fill = () => {
      const want = filter.value.trim().toLowerCase(), shown = found.filter(x => x.id.toLowerCase().includes(want))
      models.replaceChildren(...shown.map(x => h('option', {value: x.id}, `${x.id}${x.price ? `  ·  $${+x.price[0].toFixed(3)} / $${+x.price[1].toFixed(3)}` : ''}`)))
      models.value = model.value
    }
    const list = async () => {
      found = (await api('GET', `/providers/${p.id}/models`)).models
      picker.hidden = !found.length
      fill()
      models.selectedOptions[0]?.scrollIntoView({block: 'nearest'})
    }
    const say = (text, bad) => { status.hidden = false; status.className = bad ? 'note error small' : 'muted small'; status.textContent = text }
    // Lists that can already be read are shown without asking.
    if (p.key_source || (p.id === cfg.active && keyless)) list().catch(e => say(e.message, true))
    const key = h('input', {type: 'password', autocomplete: 'off', placeholder: p.key_source ? `In use: ${p.key_source}` : keyless ? 'Often not needed' : 'Paste your key'})
    const model = h('input', {value: p.model || '', placeholder: 'Model name', oninput: () => { models.value = model.value; suit() }})
    const url = h('input', {value: p.base_url || '', placeholder: p.id === 'gateway' ? 'https://openrouter.ai/api/v1' : compatible ? 'http://localhost:11434/v1' : 'Default'})
    const coords = h('select', {}, h('option', {value: 'pixel', selected: p.coords !== 'norm1000'}, 'Pixels'), h('option', {value: 'norm1000', selected: p.coords === 'norm1000'}, '0–1000 (Qwen-VL, Gemini)'))
    // The scale follows the model family; it can still be changed by hand afterwards.
    const suit = () => { if (compatible) coords.value = /gemini|gemma|qwen/i.test(model.value) && !/qwen-?2/i.test(model.value) ? 'norm1000' : 'pixel' }
    const reasoning = h('select', {tip: 'How long the model may think before answering. Thinking is most of what it writes: less of it is cheaper and, on a local server, much faster, but may be less careful.'},
      [['', 'Automatic (each step chooses)'], ['low', 'Low'], ['off', 'Off, where the model allows']].map(([v, t]) => h('option', {value: v, selected: (p.reasoning || '') === v}, t)))
    const parallel = h('input', {type: 'number', min: '1', max: '16', value: String(p.concurrency || 4)}), forget = h('input', {type: 'checkbox'})
    readers.push(() => ({id: p.id, kind: p.kind, name: p.name, model: model.value.trim(), base_url: url.value.trim(), coords: coords.value, concurrency: +parallel.value, reasoning: reasoning.value,
      ...(key.value ? {api_key: key.value.trim()} : forget.checked && {api_key: ''})}))
    const hint = {gateway: 'OpenRouter, LiteLLM, a company gateway, or any other service with an OpenAI-compatible API.',
      local: 'Ollama, vLLM, LM Studio or similar, on this computer or your network.'}[p.id]
    return h('fieldset', {}, h('legend', {}, p.name), hint && h('p', {class: 'muted small'}, hint),
      h('div', {class: 'two'}, h('label', {}, 'API key', key), h('label', {}, 'Model', model)),
      h('div', {class: 'two'}, h('label', {}, 'Server address', url), h('label', {}, 'Coordinates used', coords), h('label', {}, 'Parallel requests', parallel), h('label', {}, 'Reasoning', reasoning)),
      h('div', {class: 'row'}, h('button', {type: 'button', onclick: guard(async () => {
        say('Connecting…')
        try {
          const saved = await save()
          url.value = saved.providers.find(x => x.id === p.id).base_url || ''
          state.clearEstimate?.()
          await list()
          say(`Connected: ${found.length} model${found.length === 1 ? '' : 's'}${found.length ? '. Choose one in the list, then press Save at the bottom.' : '.'}`)
        } catch (e) { say(e.message, true) }
      })}, 'Save, test and list models'), p.key_source === 'saved' && h('label', {class: 'inline'}, forget, 'Remove saved key')), status, picker)
  })
  const number = (key, o) => [key, h('input', {type: 'number', value: String(cfg[key]), ...o})]
  const g = Object.fromEntries([number('sample_fps', {step: '.5', min: '.5', max: '10'}), number('frames_per_request', {min: '1', max: '20'}), number('image_edge', {step: 'any', min: '512', max: '2560'}), number('max_cost', {step: 'any', min: '0'})])
  const save = () => api('PUT', '/settings', {active: active.value, providers: readers.map(f => f()), ...Object.fromEntries(Object.entries(g).map(([k, e]) => [k, +e.value]))})
  const d = dialog(h('form', {onsubmit: guard(async e => { e.preventDefault(); await save(); state.clearEstimate?.(); d.close(); toast('Settings saved.') })},
    h('h2', {}, 'Settings'), h('label', {}, 'Analyse with', active), blocks,
    h('fieldset', {}, h('legend', {}, 'Analysis'), h('div', {class: 'two'},
      h('label', {}, 'Frames sent per second', g.sample_fps), h('label', {}, 'Frames per request', g.frames_per_request),
      h('label', {}, 'Frame size (long edge, px)', g.image_edge), h('label', {}, 'Spending limit per run (USD, 0 = none)', g.max_cost)),
      h('p', {class: 'muted small'}, 'More frames per second follow fast play better and cost proportionally more. The limit needs a known model price, and requests already under way can slightly exceed it.')),
    h('p', {class: 'muted small'}, 'Keys are stored in a file only your user account can read, and are sent only to the provider they belong to.'),
    h('div', {class: 'row'}, h('button', {class: 'primary', tip: 'Save the changes'}, 'Save'), h('button', {type: 'button', tip: 'Close without saving', onclick: () => d.close()}, 'Close'))))
}

// ---------- project ----------
async function openProject(id, keep = false) {
  const p = await api('GET', `/projects/${id}`)
  state.courts ||= await api('GET', '/courts')
  state.project = p
  state.setup = null
  if (!keep) Object.assign(state, {selected: new Set(), tab: 'players'})
  const r = p.result, busy = !!p.job && !p.job.done
  if (r?.players.length && !keep) state.selected.add([...r.players].sort((a, b) => b.stats.fg.attempts - a.stats.fg.attempts || b.stats.time_visible - a.stats.time_visible)[0].id)
  $('top').replaceChildren(h('button', {class: 'quiet', tip: 'Back to the list of videos', onclick: () => location.hash = ''}, '← Videos'), h('h1', {class: 'grow'}, p.name),
    ...(r ? [h('a', {href: `/api/projects/${id}/export.csv`, tip: 'Download the statistics of every player as a spreadsheet file'}, 'Export CSV'), h('a', {href: `/api/projects/${id}/export.json`, tip: 'Download all results (players, shots, events) as a data file'}, 'Export JSON'),
      h('button', {disabled: busy, tip: 'Make an MP4 of the analysed part with tags, trails and captions drawn in. Free.', onclick: openVideoExport}, 'Export video')] : []),
    ...(p.video ? [h('button', {class: 'primary', disabled: busy, tip: r ? 'Run the analysis again, for example on another part. Answers already received are reused for free.' : 'Choose a part of the video and send it to the AI for analysis', onclick: () => state.analyse()}, r ? 'Analyse again' : 'Analyse')] : []), settingsButton())
  const jobBox = h('div')
  state.view?.stop()
  state.view = p.video ? buildView(p) : null
  $('main').replaceChildren(jobBox, ...(state.view ? [state.view.root] : []))
  renderBelow()
  showJob(jobBox, p.job)
  if (busy) poll(id, jobBox)
}
state.reopen = openProject
state.analyse = guard(openAnalyze)

function showJob(box, job) {
  if (!job || (job.done && !job.error)) return box.replaceChildren(...(state.project.video_export ? [h('p', {class: 'row', style: 'margin-bottom:12px'},
    h('a', {href: `/api/projects/${state.project.id}/export.mp4`}, 'Download the video with graphics'), h('span', {class: 'muted small'}, 'A correction or a new analysis removes it, because it would show old results.'))] : []))
  const logLink = job.log && h('a', {href: `/api/projects/${state.project.id}/logs/${job.log}`, target: '_blank'}, 'What happened (log)')
  if (job.done) return box.replaceChildren(h('p', {class: 'note error', style: 'margin-bottom:12px'}, job.error, logLink ? ' ' : '', logLink || ''))
  const u = job.usage
  box.replaceChildren(h('section', {class: 'panel stack', style: 'margin-bottom:12px'},
    h('div', {class: 'row'}, h('b', {class: 'grow'}, job.stage), u && h('span', {class: 'muted num'},
      `${u.calls} requests${u.cached_calls ? `, ${u.cached_calls} from cache` : ''}${u.cost_usd != null ? ` · about $${u.cost_usd.toFixed(2)}` : ''}`),
      job.kind !== 'import' && h('button', {tip: 'Stop the analysis. What is done is kept, and analysing again resumes from there.', onclick: guard(() => api('POST', `/projects/${state.project.id}/cancel`))}, 'Stop')),
    h('progress', {max: 1, value: job.fraction}),
    u?.paused_s > 0 && h('p', {class: 'note small'}, h('b', {}, 'Waiting for the service. '),
      `It has not been answering for ${u.unavailable_s < 90 ? `${u.unavailable_s} s` : `${Math.round(u.unavailable_s / 60)} min`}: ${u.pause_reason.replace(/\.?\s*$/, '.')} `,
      `Asking again in ${u.paused_s} s. The analysis goes on by itself; nothing is lost.`),
    u?.parallel && h('p', {class: 'muted small'}, `The service asked to slow down: ${u.parallel} request${u.parallel === 1 ? '' : 's'} at a time for now.`),
    logLink && h('p', {class: 'small'}, logLink),
    u?.waiting > 0 && h('p', {class: 'muted small num'}, `${u.model} has been working on ${u.waiting === 1 ? 'a request' : `${u.waiting} requests`} for ${u.waiting_s} s${u.receiving_tokens ? ` · about ${u.receiving_tokens.toLocaleString()} tokens received` : ' · no answer yet'}`)))
}

function poll(id, box) {
  clearTimeout(pollTimer)
  pollTimer = setTimeout(async () => {
    if (location.hash.slice(1) !== id) return
    try {
      const job = await api('GET', `/projects/${id}/job`)
      if (location.hash.slice(1) !== id) return
      if (!job || job.done) {
        const video = job?.kind === 'video'
        if (video) state.at = state.view.video.currentTime
        await openProject(id, video)
        if (video && !job.error) toast('The video is ready. Use the download link at the top.')
        return
      }
      showJob(box, job)
    } catch (e) { toast(e.message) }
    poll(id, box)
  }, 700)
}

function openVideoExport() {
  const p = state.project, r = p.result, boxes = {}
  const pick = (key, text, on = true, disabled = false) => h('label', {class: 'inline'}, boxes[key] = h('input', {type: 'checkbox', checked: on && !disabled, disabled}), text)
  const unknown = !r.calibration.ok, chosen = r.players.filter(q => state.selected.has(q.id))
  const d = dialog(h('form', {onsubmit: guard(async e => {
    e.preventDefault()
    await api('POST', `/projects/${p.id}/video-export`, {...Object.fromEntries(Object.entries(boxes).map(([k, b]) => [k, b.checked])), highlight: chosen.map(q => q.id)})
    d.close()
    state.at = state.view.video.currentTime
    await openProject(p.id, true)
  })}, h('h2', {}, 'Export video'),
    h('p', {class: 'muted'}, `An MP4 of the analysed part (${(r.end - r.start).toFixed(0)} s) with the graphics drawn in. It is made on this computer and costs nothing.`),
    pick('tags', 'Player tags and rings'), pick('trail', 'Ball and movement trails'), pick('map', 'Court map in the corner', true, unknown),
    pick('captions', 'Score and shot captions'), pick('court', 'Court lines', false, unknown),
    unknown && h('p', {class: 'muted small'}, 'The court map and lines need a calibrated court. See Court setup.'),
    chosen.length > 0 && h('p', {class: 'muted small'}, `Highlighted: ${chosen.map(title).join(', ')}. Change this by selecting other players first.`),
    h('div', {class: 'row'}, h('button', {class: 'primary', tip: 'Make the video on this computer with the options ticked above'}, 'Create video'), h('button', {type: 'button', tip: 'Close without changing anything', onclick: () => d.close()}, 'Cancel'))))
}

async function openAnalyze(range = state.project.range) {
  const p = state.project, info = h('div', {class: 'stack'}), go = h('button', {class: 'primary', tip: 'Send the frames of this part to the AI and start'}, 'Start analysis')
  let n = 0
  const refresh = async () => {
    const k = ++n
    try {
      const e = await fetchEstimate(p.id, fields.value())
      if (k !== n) return
      const where = /\/\/(localhost|127\.|\[::1\])/.test(e.base_url) ? 'to the server on this computer' : `to ${e.base_url || e.provider} over the internet`
      go.disabled = false
      info.replaceChildren(...estimateText(e), h('p', {class: 'note small'}, `Still frames from this part of the video, with the people in it, are sent ${where}.`))
    } catch (err) { if (k === n) { go.disabled = true; info.replaceChildren(h('p', {class: 'note error'}, err.message)) } }
  }
  const fields = rangeFields(range, refresh)
  const d = dialog(h('form', {onsubmit: guard(async e => {
    e.preventDefault()
    await api('POST', `/projects/${p.id}/analyze`, {range: fields.value()})
    d.close()
    await openProject(p.id)
  })}, h('h2', {}, 'Analyse'), fields.root, info,
    h('div', {class: 'row'}, go, h('button', {type: 'button', tip: 'Close without changing anything', onclick: () => d.close()}, 'Cancel'))))
  refresh()
}

route()
