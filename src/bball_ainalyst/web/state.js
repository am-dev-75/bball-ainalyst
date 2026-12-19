// Copyright 2026 Andrea Marson
// SPDX-License-Identifier: Apache-2.0
// State shared by the page modules. view holds the live video page.
export const state = {project: null, view: null, selected: new Set(), tab: 'players', setup: null, courts: null, at: null,
  teams: new Set(['A', 'B']), show: {boxes: true, trails: true, court: false, loop: false}, pick: null, reopen: null}
export const $ = id => document.getElementById(id)
export const teamColor = p => p.team === 'B' ? 'var(--b)' : 'var(--a)'
export const teamHex = p => p.team === 'B' ? '#e76624' : '#338ced'
// Always the same shape: the player's id (or the name given to him), then the jersey number if known.
export const title = p => `${p.name || p.id}${p.number ? ` #${p.number}` : ''}`
export const teamName = (r, id) => { const t = r.teams.find(t => t.id === id); const n = t?.name || (t?.jersey && `${t.jersey} jerseys`.toLowerCase()); return `Team ${id}${n ? ` (${n})` : ''}` }
export const nameOf = id => { const p = state.project.result?.players.find(p => p.id === id); return p ? title(p) : 'Unknown' }
