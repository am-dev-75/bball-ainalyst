// Copyright 2026 Andrea Marson
// SPDX-License-Identifier: Apache-2.0
// Small DOM and API helpers. Text always goes in as text nodes, never as HTML:
// names and descriptions come from a model that read them off the video.
export function h(tag, attrs = {}, ...kids) {
  const el = document.createElement(tag)
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue
    if (k.startsWith('on')) el.addEventListener(k.slice(2), v)
    else if (k in el && typeof v !== 'string') el[k] = v
    else el.setAttribute(k, v)
  }
  el.append(...kids.flat(Infinity).filter(x => x != null && x !== false))
  return el
}

export function s(tag, attrs = {}, ...kids) {
  const el = document.createElementNS('http://www.w3.org/2000/svg', tag)
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null) continue
    if (k.startsWith('on')) el.addEventListener(k.slice(2), v)
    else el.setAttribute(k, v)
  }
  el.append(...kids.flat(Infinity).filter(x => x != null && x !== false))
  return el
}

export async function api(method, path, body) {
  const r = await fetch('/api' + path, {method, ...(body !== undefined && {body: JSON.stringify(body), headers: {'Content-Type': 'application/json'}})})
  const data = await r.json().catch(() => ({}))
  if (!r.ok) throw new Error(typeof data.detail === 'string' ? data.detail : `Request failed (${r.status})`)
  return data
}

let timer
export function toast(message) {
  const t = document.getElementById('toast')
  // An open dialog covers the page, so the message has to live inside it.
  const d = document.getElementById('dialog')
  ;(d.open ? d : document.body).append(t)
  t.textContent = message
  t.classList.add('on')
  clearTimeout(timer)
  timer = setTimeout(() => t.classList.remove('on'), 5000)
}

export function dialog(...kids) {
  const d = document.getElementById('dialog')
  document.body.append(document.getElementById('toast'))
  d.replaceChildren(...kids)
  if (!d.open) d.showModal()
  return d
}

export const guard = fn => async (...a) => { try { return await fn(...a) } catch (e) { toast(e.message) } }
export const clock = t => `${Math.floor(t / 60)}:${(t % 60).toFixed(1).padStart(4, '0')}`
export const val = (v, unit = '') => v == null ? '–' : `${v}${unit}`
export const words = x => (x || '').replaceAll('_', ' ')
