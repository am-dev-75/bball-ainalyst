// Copyright 2026 Andrea Marson
// SPDX-License-Identifier: Apache-2.0
import {s} from './lib.js'

// Court drawings. y points away from the camera, so it is flipped on screen:
// otherwise the map would be a mirror image of the video.
export function courtSvg(court, {half = null, extra = [], label = 'Court map'} = {}) {
  const pad = 1, L = court.length, W = court.width
  const x0 = half === 'right' ? L / 2 - 1 : -pad
  const w = half ? L / 2 + 1 + pad : L + 2 * pad
  return s('svg', {viewBox: `${x0} ${-pad} ${w} ${W + 2 * pad}`, role: 'img', 'aria-label': label},
    s('rect', {x: 0, y: 0, width: L, height: W, fill: 'var(--court)'}),
    court.lines.map(l => s('polyline', {class: 'ln', points: l.map(([x, y]) => `${x},${W - y}`).join(' ')})),
    Object.values(court.rims || {}).map(([x, y]) => s('circle', {cx: x, cy: W - y, r: .23, fill: 'none', stroke: 'var(--b)', 'stroke-width': .09})),
    extra)
}

export function halfInUse(result) {
  const mid = result.court.length / 2
  let left = 0, right = 0
  const count = c => c && (c[0] < mid + .5 ? left++ : right++)
  for (const p of result.players) for (let i = 0; i < p.court.length; i += 15) count(p.court[i])
  for (const q of result.shots) count(q.court)
  if (!left && !right) return null
  return left / (left + right) > .97 ? 'left' : right / (left + right) > .97 ? 'right' : null
}

const RAMP = ['#1757ac', '#1b64be', '#2370cd', '#338ced', '#6aabf1', '#9dc8f7'] // one hue, dark to light

export function shotChart(result, shots, player, onshot) {
  const W = result.court.width, marks = [], bins = new Map()
  for (const c of player.court) if (c) {
    const k = `${Math.floor(c[0])},${Math.floor(c[1])}`
    bins.set(k, (bins.get(k) || 0) + 1)
  }
  const top = Math.max(1, ...bins.values())
  for (const [k, n] of bins) {
    const [i, j] = k.split(',').map(Number)
    marks.push(s('rect', {x: i + .04, y: W - j - 1 + .04, width: .92, height: .92, rx: .15, opacity: .75,
      fill: RAMP[Math.min(RAMP.length - 1, Math.floor(n / top * RAMP.length))]},
      s('title', {}, `${(n / result.fps).toFixed(1)} s here`)))
  }
  for (const q of shots) if (q.court) {
    const x = q.court[0], y = W - q.court[1], cross = `M${x - .25} ${y - .25}l.5 .5m0 -.5l-.5 .5`
    marks.push(s('g', {style: 'cursor:pointer', onclick: () => onshot(q)},
      s('title', {}, `${q.time.toFixed(1)} s · ${q.result}${q.distance ? ` · ${q.distance} m` : ''}`),
      s('circle', {cx: x, cy: y, r: .6, fill: 'transparent'}),
      q.result === 'made' ? s('circle', {cx: x, cy: y, r: .3, fill: '#0aac23', stroke: '#0b1016', 'stroke-width': .1})
        : [s('path', {d: cross, stroke: '#0b1016', 'stroke-width': .34, 'stroke-linecap': 'round'}),
           s('path', {d: cross, stroke: q.result === 'missed' ? '#ff6b6b' : '#c4ced6', 'stroke-width': .15, 'stroke-linecap': 'round'})]))
  }
  return courtSvg(result.court, {half: halfInUse(result), extra: marks, label: 'Shot chart'})
}
