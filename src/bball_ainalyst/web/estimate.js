// Copyright 2026 Andrea Marson
// SPDX-License-Identifier: Apache-2.0
// Cost estimates. They are calculated by the local server: nothing is sent to the AI provider.
import {api, guard, h} from './lib.js'
import {state} from './state.js'

const field = v => h('input', {type: 'number', step: 'any', min: '0', value: String(+v.toFixed(1))})

/** Two time fields with "Use current position" buttons. */
export function rangeFields(range, onchange) {
  const from = field(range[0]), to = field(range[1])
  const here = input => h('button', {type: 'button', tip: 'Put here the time the video is paused at', onclick: () => { input.value = state.view.video.currentTime.toFixed(1); onchange() }}, 'Use current position')
  from.oninput = to.oninput = onchange
  return {value: () => [+from.value, +to.value],
    root: h('div', {class: 'two'}, h('label', {}, 'From (seconds)', from, here(from)), h('label', {}, 'To (seconds)', to, here(to)))}
}

export const fetchEstimate = (id, range) => api('POST', `/projects/${id}/estimate`, {range})

export function estimateText(e) {
  const [lo, hi] = e.cost_usd, known = lo != null
  return [h('p', {}, h('b', {}, known ? `About $${lo.toFixed(2)} to $${hi.toFixed(2)}` : 'Cost unknown for this model'),
    ` · ${e.frames} frames · about ${e.requests} requests · ${e.provider}, ${e.model}`),
    known && e.max_cost > 0 && hi > e.max_cost && h('p', {class: 'note small'},
      `This may reach your spending limit of $${e.max_cost.toFixed(2)} and stop before it finishes. Choose a shorter part or a cheaper model, or raise the limit in Settings.`),
    e.coords_doubt && h('p', {class: 'note small'}, 'This kind of model usually gives positions on a 0–1000 scale, but Settings says Pixels. Players would probably be marked in the wrong place. Change "Coordinates used" in Settings first.'),
    h('p', {class: 'muted small'}, `A rough estimate: it grows with the number of players and how much the model reasons.${known && e.max_cost ? ` The run stops at $${e.max_cost.toFixed(2)}.` : ''}`)].filter(Boolean)
}

/** The estimator shown beside a video that has not been analysed. */
export function estimator(project, analyse) {
  const out = h('div', {class: 'stack', 'aria-live': 'polite'})
  let turn = 0
  const clear = () => { turn++; out.replaceChildren() } // an old figure must not sit next to new inputs
  const range = rangeFields(project.range, clear)
  state.clearEstimate = clear
  const run = guard(async e => {
    e.preventDefault()
    clear()
    const mine = turn, chosen = range.value()
    try {
      const found = await fetchEstimate(project.id, chosen)
      if (mine !== turn) return
      out.replaceChildren(...estimateText(found), h('div', {}, h('button', {type: 'button', class: 'primary', tip: 'Review the settings and start the analysis of this part', onclick: () => analyse(chosen)}, 'Analyse this part…')))
    } catch (err) { if (mine === turn) out.replaceChildren(h('p', {class: 'note error'}, err.message)) }
  })
  return h('form', {class: 'stack', onsubmit: run}, h('h3', {}, 'Cost estimate'), range.root,
    h('div', {class: 'row'}, h('button', {tip: 'Work out what analysing this part would cost. Nothing is sent to the AI.'}, 'Estimate cost'), h('span', {class: 'muted small'}, 'Free: nothing is sent to the AI provider.')), out)
}
