// Copyright 2026 Andrea Marson
// SPDX-License-Identifier: Apache-2.0
// The video with its overlay, the live court map, playback controls and timeline.
import {api, clock, h, s, toast, words} from './lib.js'
import {courtSvg, halfInUse} from './court.js'
import {$, state, teamColor, teamHex, teamName, title, nameOf} from './state.js'
import {estimator} from './estimate.js'
import {drawSetup, renderBelow, setupPointer} from './panels.js'

export function buildView(p) {
  const r = p.result, fps = p.video.fps, VW = p.video.width, VH = p.video.height
  const video = h('video', {src: `/api/projects/${p.id}/video`, playsInline: true, preload: 'auto'})
  const canvas = h('canvas'), screen = h('div', {class: 'screen'}, video, canvas), ctx = canvas.getContext('2d')
  const index = new Map((r?.players || []).map(q => [q.id, new Map(q.frames.map((f, i) => [f, i]))]))
  const ballAt = new Map((r?.ball.frames || []).map((f, i) => [f, r.ball.xy[i]]))
  const layer = s('g'), head = h('div', {class: 'head'}), time = h('span', {class: 'num'})
  const play = h('button', {tip: 'Play or pause (Space, or click the video)', onclick: () => video.paused ? video.play() : video.pause()}, 'Play')
  const pct = t => `${100 * t / p.video.duration}%`
  const seek = t => { video.currentTime = Math.max(0, Math.min(p.video.duration - .01, t)) + .0005 }

  const marker = (cls, t, text, to, glyph = '') => h('button', {class: cls, style: `left:${pct(t)}`, tip: text, 'aria-label': text, onclick: () => seek(to)}, glyph)
  const line = h('div', {class: 'timeline'},
    h('div', {class: 'bar'}, r && h('div', {class: 'range', style: `left:${pct(r.start)};width:${pct(r.end - r.start)}`})),
    (r?.events || []).filter(e => e.type !== 'pass').map(e => marker(`event ${e.type}`, e.time, `${clock(e.time)} ${e.title}`, e.time - .5)),
    (r?.shots || []).map(q => marker(`shot ${q.result}`, q.time, `${clock(q.time)} ${nameOf(q.player)}: ${q.result}`, q.time - 1, {made: '✓', missed: '✕'}[q.result] || '?')), head)
  // What the slider last crossed, shown under the video for a few seconds: the same
  // events and shots that have a mark on the timeline.
  const HOLD = 4
  const said = [...(r?.events || []).filter(e => e.type !== 'pass').map(e => ({t: e.time, kind: e.type, warn: e.type === 'mistake',
      title: e.title, who: nameOf(e.player) + (e.other_player ? ` → ${nameOf(e.other_player)}` : ''), detail: e.detail})),
    ...(r?.shots || []).map(q => ({t: q.time, kind: `shot ${q.result}`, warn: q.result === 'missed',
      title: `${q.value}-point ${words(q.type) || 'shot'}${q.distance ? ` from ${q.distance} m` : ''}`,
      who: nameOf(q.player), detail: [q.evidence, q.form_note].filter(Boolean).join(' ')}))].sort((a, b) => a.t - b.t)
  const caption = h('div', {class: 'caption', 'aria-live': 'polite'})
  let shown
  const tell = t => {
    const e = said.findLast(x => x.t <= t + .05)
    const now = e && t - e.t < HOLD ? e : null
    if (now === shown) return
    shown = now
    caption.replaceChildren(...(now ? [h('span', {class: 'num muted'}, clock(now.t)), h('span', {class: `tag ${now.warn ? 'warn' : ''}`}, words(now.kind)),
      now.title !== words(now.kind) && h('b', {}, now.title), now.who && h('span', {class: 'muted'}, now.who), now.detail && h('span', {class: 'detail'}, now.detail)] : []))
  }

  const scrub = e => { const b = line.getBoundingClientRect(); seek(Math.max(0, Math.min(1, (e.clientX - b.left) / b.width)) * p.video.duration) }
  line.onpointerdown = e => { if (e.target.tagName !== 'BUTTON') { line.setPointerCapture(e.pointerId); scrub(e); line.onpointermove = scrub } }
  line.onpointerup = line.onpointercancel = () => line.onpointermove = null

  const toggle = (key, text, tip) => h('button', {'aria-pressed': String(state.show[key]), tip, onclick: e => {
    state.show[key] = !state.show[key]
    e.target.setAttribute('aria-pressed', state.show[key])
    draw()
  }}, text)
  const speed = h('select', {'aria-label': 'Playback speed', tip: 'Playback speed', onchange: () => video.playbackRate = +speed.value}, [.25, .5, 1, 1.5, 2].map(x => h('option', {value: String(x), selected: x === 1}, `${x}×`)))

  // Loops the analysed part, or the whole video before an analysis.
  const loop = toggle('loop', 'Loop', r ? 'Repeat the analysed part (L)' : 'Repeat the video (L)')
  const loopStart = r ? r.start : 0, loopEnd = r ? Math.min(r.end, p.video.duration) : p.video.duration
  const again = () => { if (state.show.loop && !video.paused && !video.seeking && video.currentTime >= loopEnd - 1 / fps) seek(loopStart) }

  const mapBox = h('div', {class: 'panel map'})
  const busy = p.job && !p.job.done
  state.clearEstimate = null
  if (!r) mapBox.append(h('h2', {}, busy ? 'Analysis running' : 'Not analysed yet'),
    ...(busy ? [] : [p.updated_video && h('p', {class: 'note'}, 'This video was updated: the browser showed it wider, or a few frames off, from what the analysis read, so court points could not fit. Its old results and court points were removed. Analyse it again, then set up the court if needed.'),
      h('p', {class: 'muted'}, 'Choose a part of the video to see what it would cost. A clip of 20 to 60 seconds is a good start.'), estimator(p, state.analyse)]))
  else {
    mapBox.append(h('div', {class: 'row'}, h('h2', {class: 'grow'}, 'Court map'), h('span', {class: 'muted small'}, 'Estimated positions')),
      r.calibration.ok ? courtSvg(r.court, {half: halfInUse(r), extra: layer})
        : h('div', {class: 'stack grow'}, h('p', {class: 'note'}, 'The court position is unknown, so distances, speeds, zones and shot angles are not available yet.'),
          h('button', {tip: 'Mark the rims and court points so positions and distances can be measured', onclick: () => { state.tab = 'court'; renderBelow(); draw() }}, 'Set up the court')),
      h('div', {class: 'legend'}, ...(r.solo ? [] : ['A', 'B']).filter(t => r.players.some(q => q.team === t)).map(t => h('span', {}, h('i', {class: 'dot', style: `background:var(--${t.toLowerCase()})`}), teamName(r, t))),
        h('span', {}, 'White ring in the video: ball')))
  }
  const root = h('div', {}, h('div', {class: 'stage'}, h('div', {class: 'player'}, screen, r && caption), mapBox),
    h('div', {class: 'controls'}, play, h('button', {'aria-label': 'Back one frame', tip: 'Back one frame (←; Shift+← one second)', onclick: () => seek(video.currentTime - 1 / fps)}, '‹'),
      h('button', {'aria-label': 'Forward one frame', tip: 'Forward one frame (→; Shift+→ one second)', onclick: () => seek(video.currentTime + 1 / fps)}, '›'), speed, loop, time, h('span', {class: 'grow'}),
      r && [toggle('boxes', 'Player tags', 'Show each player\'s id and number on the video. Click a player to select him.'), toggle('trails', 'Trails', 'Show the ball\'s path in the video and, on the court map, the path of the selected players'), r.calibration.ok && toggle('court', 'Court lines', 'Draw the court lines over the video, to check the court setup')]), line, h('div', {id: 'below'}))

  let frame = 0, running = true, overlay = null, loading = false, toVideo = null

  async function loadOverlay() {
    if (loading || (overlay && (r.calibration.static || overlay.frame === frame))) return
    loading = true
    const f = frame
    try { overlay = {frame: f, lines: (await api('GET', `/projects/${p.id}/court-overlay?frame=${f}`)).lines} } catch { overlay = {frame: f, lines: []} }
    loading = false
    if (running) draw()
  }

  function draw() {
    const rect = video.getBoundingClientRect(), dpr = devicePixelRatio || 1
    time.textContent = `${clock(frame / fps)} / ${clock(p.video.duration)}`
    head.style.left = pct(frame / fps)
    tell(frame / fps)
    if (!rect.width || !rect.height) return
    canvas.width = rect.width * dpr
    canvas.height = rect.height * dpr
    const k = Math.min(canvas.width / VW, canvas.height / VH), ox = (canvas.width - VW * k) / 2, oy = (canvas.height - VH * k) / 2
    toVideo = e => { const b = canvas.getBoundingClientRect(); return [((e.clientX - b.left) * dpr - ox) / k, ((e.clientY - b.top) * dpr - oy) / k] }
    if (!r) return
    ctx.setTransform(k, 0, 0, k, ox, oy)
    const px = dpr / k // one CSS pixel in video units
    if ((state.show.court || state.setup) && r.calibration.ok) {
      loadOverlay()
      if (overlay && (r.calibration.static || Math.abs(overlay.frame - frame) < 4)) {
        ctx.strokeStyle = '#19d3ae'; ctx.lineWidth = 1.5 * px; ctx.globalAlpha = .8
        for (const l of overlay.lines) { ctx.beginPath(); l.forEach(([x, y], i) => i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)); ctx.stroke() }
        ctx.globalAlpha = 1
      }
    }
    if (state.setup) return drawSetup(ctx, px)
    layer.replaceChildren()
    for (const q of r.players) drawPlayer(q, px)
    if (state.show.trails) {
      ctx.strokeStyle = '#ffd24a'; ctx.lineWidth = 2 * px; ctx.beginPath()
      let last = false
      for (let f = frame - Math.round(.6 * fps); f <= frame; f++) {
        const b = ballAt.get(f)
        if (b) last ? ctx.lineTo(...b) : ctx.moveTo(...b)
        last = !!b
      }
      ctx.stroke()
    }
    const b = ballAt.get(frame)
    if (b) { ctx.strokeStyle = '#fff'; ctx.lineWidth = 2 * px; ctx.beginPath(); ctx.arc(...b, 11 * px, 0, 7); ctx.stroke() }
  }

  function drawPlayer(q, px) {
    const at = index.get(q.id), i = at.get(frame), on = state.selected.has(q.id), CW = r.court.width
    if (state.show.trails && on) {
      const pts = []
      for (let f = frame - Math.round(2 * fps); f <= frame; f += 3) { const c = q.court[at.get(f)]; if (c) pts.push(`${c[0]},${CW - c[1]}`) }
      if (pts.length > 1) layer.append(s('polyline', {points: pts.join(' '), fill: 'none', stroke: teamColor(q), 'stroke-width': .12, opacity: .8}))
    }
    if (i == null) return
    if (q.court[i]) {
      const x = q.court[i][0], y = CW - q.court[i][1]
      layer.append(s('g', {style: 'cursor:pointer', onclick: () => state.pick(q.id)}, s('title', {}, title(q)),
        s('circle', {cx: x, cy: y, r: on ? .55 : .42, fill: teamColor(q), stroke: on ? '#fff' : '#0b1016', 'stroke-width': .1}),
        s('text', {x, y: y + .17, 'font-size': .5, 'text-anchor': 'middle', fill: '#fff', 'font-weight': 700}, q.number || q.id.slice(1))))
    }
    if (!state.show.boxes) return
    const [x1, y1, x2, y2] = q.boxes[i], cx = (x1 + x2) / 2, bw = Math.max(1, x2 - x1)
    ctx.strokeStyle = teamHex(q); ctx.lineWidth = (on ? 3 : 1.8) * px
    ctx.beginPath(); ctx.ellipse(cx, y2, bw * .5, bw * .15, 0, 0, 7); ctx.stroke()
    ctx.font = `600 ${12 * px}px system-ui`
    const text = title(q), w = ctx.measureText(text).width + 14 * px, y = Math.max(20 * px, y1 - 6 * px)
    ctx.fillStyle = '#0b1016dd'; ctx.fillRect(cx - w / 2, y - 17 * px, w, 19 * px)
    ctx.fillStyle = teamHex(q); ctx.fillRect(cx - w / 2, y - 17 * px, 3 * px, 19 * px)
    ctx.fillStyle = '#fff'; ctx.fillText(text, cx - w / 2 + 8 * px, y - 3 * px)
  }

  // The frame callback reports exactly which frame is on screen.
  const onFrame = (_, meta) => { if (!running) return; frame = Math.round(meta.mediaTime * fps); draw(); again(); video.requestVideoFrameCallback(onFrame) }
  const tick = () => { if (!running) return; const f = Math.floor(video.currentTime * fps + .01); if (f !== frame) { frame = f; draw(); again() } requestAnimationFrame(tick) }
  'requestVideoFrameCallback' in video ? video.requestVideoFrameCallback(onFrame) : requestAnimationFrame(tick)
  video.onplay = video.onpause = () => { play.textContent = video.paused ? 'Play' : 'Pause' }
  video.onloadedmetadata = () => { draw(); if (state.at != null) seek(state.at); else if (r) seek(r.start); state.at = null }
  video.ontimeupdate = again // also covers a page that is not being drawn
  video.onended = () => { if (running && state.show.loop) { seek(loopStart); video.play() } }
  video.onerror = () => running && toast('The video could not be played.')
  const size = new ResizeObserver(() => draw())
  size.observe(screen)
  // A click on a player selects him (or marks a point during court setup); anywhere else plays or pauses.
  canvas.onpointerdown = e => {
    if (r && toVideo) {
      const [x, y] = toVideo(e)
      if (state.setup) return setupPointer(e, x, y)
      if (state.show.boxes) {
        const hit = r.players.find(q => { const b = q.boxes[index.get(q.id).get(frame)]; return b && x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3] })
        if (hit) return state.pick(hit.id)
      }
    }
    video.paused ? video.play() : video.pause()
  }
  return {root, loop, video, screen, canvas, draw, seek, frame: () => frame, toVideo: e => toVideo(e),
    stop() { running = false; size.disconnect(); video.pause(); video.removeAttribute('src'); video.load() }}
}

addEventListener('keydown', e => {
  const v = state.view
  if (!v || $('dialog').open || /INPUT|SELECT|TEXTAREA|BUTTON/.test(e.target.tagName)) return
  const step = e.shiftKey ? 1 : 1 / state.project.video.fps
  if (e.key === ' ') { e.preventDefault(); v.video.paused ? v.video.play() : v.video.pause() }
  if (e.key.toLowerCase() === 'l' && !e.ctrlKey && !e.metaKey && !e.altKey) v.loop.click()
  if (e.key === 'ArrowLeft') v.seek(v.video.currentTime - step)
  if (e.key === 'ArrowRight') v.seek(v.video.currentTime + step)
})
