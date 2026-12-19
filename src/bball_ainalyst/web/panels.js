// Copyright 2026 Andrea Marson
// SPDX-License-Identifier: Apache-2.0
// Everything below the video: players, shots, events and court setup.
import {api, clock, dialog, guard, h, s, toast, val, words} from './lib.js'
import {courtSvg, shotChart} from './court.js'
import {$, state, teamColor, teamName, title, nameOf} from './state.js'

state.pick = id => {
  state.selected.has(id) ? state.selected.delete(id) : state.selected.add(id)
  renderBelow()
  state.view.draw()
}

async function sendEdit(body) {
  const id = state.project.id
  await api('PATCH', `/projects/${id}/edits`, body)
  state.at = state.view.video.currentTime
  await state.reopen(id, true)
}

export function renderBelow() {
  const box = $('below'), r = state.project?.result
  if (!box || !r) return
  if (state.tab !== 'court') { state.setup = null; state.view.screen.classList.remove('placing') }
  const TAB_TIPS = {players: 'Statistics, grade and coaching report of each player', teams: 'Statistics of one team, or both side by side', shots: 'Every shot found, to check and correct', events: 'Passes, mistakes and good plays the AI noticed', court: 'Mark the rims and court points so positions and distances can be measured'}
  const tabs = {players: 'Players', ...(!r.solo && Object.keys(r.team_stats || {}).length && {teams: 'Teams'}), shots: `Shots (${r.shots.length})`, events: `Events (${r.events.length})`, court: 'Court setup'}
  if (!tabs[state.tab]) state.tab = 'players'
  const body = {players: playersTab, teams: teamsTab, shots: shotsTab, events: eventsTab, court: courtTab}[state.tab]()
  box.replaceChildren(h('p', {class: 'muted', style: 'margin-bottom:10px'}, r.summary), ...checks(r), cards(r), costLine(state.project),
    h('div', {class: 'tabs', role: 'tablist'}, Object.entries(tabs).map(([k, t]) => h('button', {role: 'tab', 'aria-selected': String(state.tab === k), tip: TAB_TIPS[k],
      onclick: () => { state.tab = k; renderBelow(); state.view.draw() }}, t))), body)
}

// Warnings about the rim and the court fit, with the way out.
function checks(r) {
  const c = r.calibration, d = c.rim_doubt, out = []
  const toCourt = () => { state.tab = 'court'; renderBelow(); state.view.draw() }
  if (d) out.push(h('div', {class: 'note stack', style: 'margin-bottom:12px'},
    h('p', {}, h('b', {}, 'The shots may be wrong. '), `The ball's path points at a rim in another place: ${d.decided} shot${d.decided === 1 ? '' : 's'} can be judged there, against ${d.current ?? 'none'} at the rim in use.`),
    h('div', {class: 'row'}, h('button', {class: 'primary', tip: 'Move the rim to where the ball\'s flights point', onclick: guard(() => useSuggestedRim(d))}, 'Use the suggested rim'),
      h('button', {tip: 'Open Court setup and click the rim in the video', onclick: toCourt}, 'Mark it myself'))))
  if (c.problems.length) out.push(h('div', {class: 'note', style: 'margin-bottom:12px'},
    h('b', {}, c.ok ? 'This court setup looks wrong: ' : 'No court map: '), `${c.problems.join('; ')}. `,
    c.ok ? 'Positions, distances and speeds are shown but unreliable. ' : 'Positions, distances and speeds need a court you can trust. ',
    h('button', {class: 'quiet', tip: 'Mark the rims and court points yourself', onclick: toCourt}, 'Open Court setup')))
  if (r.gaps?.length) out.push(gapsNote(r.gaps))
  if (c.rim_corrected) out.push(h('p', {class: 'muted small', style: 'margin-bottom:10px'}, 'The rim was moved to where a close-up and the ball\'s path agree.'))
  return out
}

// Parts the model could not do even after asking again. The analysis went on without them.
const GAP_NAMES = {players: 'players and ball not found', shot: 'shot not checked by the model', events: 'plays not read', rim: 'rim close-up not done'}
function gapsNote(gaps) {
  const span = g => g.from === g.to ? clock(g.from) : `${clock(g.from)}–${clock(g.to)}`
  const shown = gaps.slice(0, 6).map(g => `${span(g)} ${GAP_NAMES[g.stage] || g.stage}`)
  return h('div', {class: 'note stack', style: 'margin-bottom:12px'},
    h('p', {}, h('b', {}, `${gaps.length} part${gaps.length === 1 ? ' was' : 's were'} not analysed. `),
      `The model kept failing on ${gaps.length === 1 ? 'it' : 'them'}, so the analysis went on without: `,
      shown.join('; '), gaps.length > shown.length ? `; and ${gaps.length - shown.length} more.` : '.'),
    h('p', {class: 'muted small'}, `Last error: ${gaps[gaps.length - 1].error}`),
    h('div', {class: 'row'}, h('button', {class: 'primary', tip: 'Ask the AI again only for the parts that failed', onclick: guard(retryGaps)}, 'Try the missing parts again'),
      h('span', {class: 'muted small'}, 'Finished parts are kept, so only the missing ones are paid for.')))
}

async function retryGaps() {
  const p = state.project
  await api('POST', `/projects/${p.id}/analyze`, {range: p.range})
  await state.reopen(p.id, true)
}

async function useSuggestedRim(d) {
  const keep = state.project.result.calibration.rims.filter(q => q.side !== d.side)
  await sendEdit({calibration: {rims: [...keep, {frame: d.frame, side: d.side, x: d.x, y: d.y, w: d.w}]}})
  toast('Rim moved. Analyse again so the new shots can be judged: unchanged requests are free.')
}

const usd = v => `$${v.toFixed(v > 0 && v < .1 ? 3 : 2)}`
function costLine({run, spent}) {
  if (!run) return ''
  const known = run.cost_usd != null
  const source = run.cost_source === 'charged' ? 'as charged by the provider' : 'calculated from the tokens used and list prices'
  const took = run.seconds ? `took ${run.seconds < 90 ? `${run.seconds} s` : `${Math.round(run.seconds / 60)} min`}` : ''
  const all = spent.runs > 1 ? `all ${spent.runs} runs of this video: ${spent.complete ? '' : 'at least '}${usd(spent.cost_usd)}` : ''
  return h('p', {class: 'muted small num', style: 'margin-bottom:12px'}, 'Analysis cost: ',
    h('b', {style: 'color:var(--ink)'}, known ? usd(run.cost_usd) : 'unknown for this model'), known ? ` ${source} · ` : ' · ',
    [`${run.calls} requests${run.cached_calls ? ` and ${run.cached_calls} free from cache` : ''}`,
      `${(run.input_tokens + run.output_tokens).toLocaleString()} tokens`, `${run.provider}, ${run.model}`, took, all].filter(Boolean).join(' · '),
    run.log ? [' · ', h('a', {href: `/api/projects/${state.project.id}/logs/${run.log}`, target: '_blank'}, 'log')] : '')
}

const card = (label, value, extra) => h('div', {class: 'card'}, h('span', {}, label), h('b', {class: 'num'}, String(value)), extra && h('span', {}, extra))
function cards(r) {
  const made = r.shots.filter(q => q.result === 'made').length, judged = r.shots.filter(q => q.result !== 'unclear').length
  const count = (...t) => r.events.filter(e => t.includes(e.type)).length
  const points = t => r.players.filter(p => p.team === t).reduce((n, p) => n + p.stats.points, 0)
  return h('div', {class: 'cards'}, card('Analysed', `${(r.end - r.start).toFixed(0)} s`, `${r.players.length} player${r.players.length === 1 ? '' : 's'}`),
    card('Shots made', `${made}/${judged}`, judged ? `${Math.round(100 * made / judged)}%` : 'no shots found'),
    r.solo ? card('Longest streak', Math.max(0, ...r.players.map(p => p.stats.best_streak)), 'makes in a row') : card('Points', `${points('A')} – ${points('B')}`, 'team A – team B'),
    !r.solo && card('Passes completed', count('pass')), !r.solo && card('Rebounds', count('rebound_offensive', 'rebound_defensive')),
    card('Mistakes noted', count('mistake')))
}

// ---------- players ----------
const made = x => x.attempts ? `${x.made}/${x.attempts} (${Math.round(x.pct)}%)` : '–'
const kv = rows => h('dl', {class: 'kv'}, rows.filter(Boolean).map(([k, v]) => [h('dt', {}, k), h('dd', {}, String(v))]))
const block = (name, ...kids) => h('section', {class: 'panel'}, h('h2', {}, name), kids)
const plusMinus = (v, sd, unit) => v == null ? '–' : `${v}${unit}${sd != null ? ` ± ${sd}` : ''}`

function playersTab() {
  const r = state.project.result, chosen = r.players.filter(p => state.selected.has(p.id))
  if (!r.players.length) return h('p', {class: 'note'}, 'No players were found in this part of the video.')
  // One click selects every player of a team (or clears them when all are selected already).
  const teams = r.solo ? [] : ['A', 'B'].filter(t => r.players.some(p => p.team === t))
  const whole = t => { const ps = r.players.filter(p => p.team === t), all = ps.every(p => state.selected.has(p.id))
    ps.forEach(p => all ? state.selected.delete(p.id) : state.selected.add(p.id)); renderBelow(); state.view.draw() }
  const allOf = t => r.players.filter(p => p.team === t).every(p => state.selected.has(p.id))
  return h('div', {}, teams.length > 0 && h('div', {class: 'row', style: 'margin-bottom:8px'}, h('span', {class: 'muted small'}, 'Select a whole team:'),
      teams.map(t => h('button', {'aria-pressed': String(allOf(t)), tip: allOf(t) ? `Deselect every player of ${teamName(r, t)}` : `Select every player of ${teamName(r, t)}, to compare them`, onclick: () => whole(t)},
        h('i', {class: 'dot', style: `background:var(--${t.toLowerCase()});margin:0 6px 0 0`}), teamName(r, t)))),
    h('div', {class: 'chips'}, r.players.map(p => h('button', {class: 'chip', 'aria-pressed': String(state.selected.has(p.id)), tip: `${p.team ? `Team ${p.team}. ` : ''}Grade ${p.grade.letter}: overall mark from A (best) to F for this clip. Click to show or hide this player's details; select several to compare them.`, onclick: () => state.pick(p.id)},
    h('i', {class: 'dot', style: `background:${teamColor(p)};margin:0`}), h('span', {}, title(p)), h('span', {class: 'grade'}, p.grade.letter)))),
    !chosen.length && h('p', {class: 'muted'}, 'Select one player for details, or several to compare them.'),
    chosen.length > 1 && compare(chosen), chosen.map(detail))
}

const COMPARE = [['Grade', p => p.grade.letter], ['Points', p => p.stats.points], ['Field goals', p => made(p.stats.fg)], ['Three-pointers', p => made(p.stats.three)],
  ['Effective FG%', p => val(p.stats.efg, '%')], ['Points per shot', p => val(p.stats.points_per_shot)], ['Entry angle', p => val(p.stats.entry_angle, '°')],
  ['Assists', p => p.stats.assists], ['Passes', p => p.stats.passes], ['Rebounds', p => p.stats.rebounds], ['Steals', p => p.stats.steals], ['Blocks', p => p.stats.blocks],
  ['Turnovers', p => p.stats.turnovers], ['Mistakes', p => p.stats.mistakes], ['Distance', p => val(p.stats.distance_m, ' m')], ['Average speed', p => val(p.stats.avg_speed, ' m/s')],
  ['Top speed', p => val(p.stats.top_speed, ' m/s')], ['Time with ball', p => val(p.stats.possession_s, ' s')], ['Time on screen', p => val(p.stats.time_visible, ' s')]]
const compare = ps => h('section', {class: 'panel', style: 'margin-bottom:12px'}, h('h2', {}, 'Comparison'), h('div', {class: 'scroll'}, h('table', {},
  h('thead', {}, h('tr', {}, h('th', {}, ''), ps.map(p => h('th', {class: 'n'}, title(p))))),
  h('tbody', {}, COMPARE.map(([name, f]) => h('tr', {}, h('td', {}, name), ps.map(p => h('td', {class: 'n'}, String(f(p))))))))))

const splitTable = (head, data) => h('table', {style: 'margin-top:8px'}, h('thead', {}, h('tr', {}, h('th', {}, head), h('th', {class: 'n'}, 'Made'), h('th', {class: 'n'}, '%'))),
  h('tbody', {}, Object.entries(data).map(([k, x]) => h('tr', {}, h('td', {}, words(k)), h('td', {class: 'n'}, `${x.made}/${x.attempts}`), h('td', {class: 'n'}, String(Math.round(x.pct)))))))
const meter = v => h('div', {class: 'meter'}, h('i', {style: `width:${v}%`}))
const bars = data => Object.entries(data).slice(0, 7).map(([k, v]) => h('div', {class: 'part'}, h('div', {class: 'row'}, h('span', {class: 'grow'}, words(k)), h('span', {class: 'num muted'}, `${v}%`)), meter(v)))

function detail(p) {
  const r = state.project.result, t = p.stats, g = p.grade, shots = r.shots.filter(q => q.player === p.id), has = o => Object.keys(o).length > 0
  const ev = r.events.filter(e => e.player === p.id && (e.type === 'mistake' || e.type === 'good_play')), report = state.project.reports[p.id]
  // Still being written, perhaps since before the page was reloaded: keep checking.
  const pending = state.project.writing?.[p.id]
  if (pending) follow(state.project.id, p.id)
  const busy = pending || writing[`${state.project.id}/${p.id}`]
  return h('article', {style: 'margin-bottom:22px'}, h('div', {class: 'row', style: 'margin:8px 0 10px'}, h('i', {class: 'dot', style: `background:${teamColor(p)}`}), h('h2', {}, title(p)),
    h('span', {class: 'muted grow'}, [p.name && p.id, p.description].filter(Boolean).join(' · ')),
    h('button', {tip: 'Give a name or number, change the team, combine with another player or remove', onclick: () => editPlayer(p)}, 'Edit player'), h('button', {id: `report-${p.id}`, disabled: !!busy, tip: 'Ask the AI for a written report with strengths, weaknesses and drills (a small cost)', onclick: guard(() => writeReport(p))}, busy ? 'Writing…' : 'Write coaching report')),
    h('div', {class: 'cols'},
      block(`Grade: ${g.letter}${g.score != null ? ` (${g.score})` : ''}`, g.provisional && h('p', {class: 'muted small'}, 'Provisional: based on little evidence.'),
        g.parts.map(q => h('div', {class: 'part'}, h('div', {class: 'row'}, h('b', {class: 'grow'}, q.name), h('span', {class: 'num'}, `${q.letter} (${q.score})`)), meter(q.score), h('p', {class: 'muted small'}, q.why))),
        !g.parts.length && h('p', {class: 'muted'}, 'Nothing to grade in this clip.')),
      block('Shooting', kv([['Points', t.points], ['Field goals', made(t.fg)], ['Two-pointers', made(t.two)], ['Three-pointers', made(t.three)], ['Free throws', made(t.ft)], ['Effective FG%', val(t.efg, '%')],
        ['Points per shot', val(t.points_per_shot)], ['Average distance', val(t.shot_distance, ' m')], ['Best streak', t.best_streak], !r.solo && ['Open', made(t.open)], !r.solo && ['Contested', made(t.contested)],
        t.unclear_shots > 0 && ['Result unclear', t.unclear_shots]])),
      block('Shot mechanics', t.arcs_measured ? kv([['Release angle', plusMinus(t.release_angle, t.release_angle_spread, '°')], ['Entry angle', plusMinus(t.entry_angle, t.entry_angle_spread, '°')],
        ['Release height', val(t.release_height, ' m')], ['Peak height', val(t.peak_height, ' m')], ['Release speed', val(t.release_speed, ' m/s')], ['Arcs measured', `${t.arcs_measured} of ${shots.length}`]])
        : h('p', {class: 'muted', style: 'margin-top:8px'}, shots.length ? 'No arc could be measured. This needs a calibrated court and a clear view of the ball in the air.' : 'No shots.'),
        has(t.form_issues) && [h('h3', {style: 'margin-top:12px'}, 'Form issues seen'), kv(Object.entries(t.form_issues).map(([k, n]) => [words(k), `${n}×`]))]),
      r.calibration.ok && block('Shots and positions', h('div', {style: 'margin-top:8px'}, shotChart(r, shots, p, q => state.view.seek(q.time - 1))),
        h('div', {class: 'legend'}, h('span', {}, '● made'), h('span', {}, '✕ missed'), h('span', {}, 'Lighter blue: more time there'))),
      has(t.by_zone) && block('By zone and type', splitTable('Zone', t.by_zone), has(t.by_type) && splitTable('Type', t.by_type)),
      block('Movement', kv([['Time on screen', val(t.time_visible, ' s')], ['Distance', val(t.distance_m, ' m')], ['Average speed', val(t.avg_speed, ' m/s')], ['Top speed', val(t.top_speed, ' m/s')],
        ['Sprints (over 5 m/s)', val(t.sprints)], ['Sprint distance', val(t.sprint_m, ' m')]])),
      block('With the ball', kv([['Touches', t.touches], ['Time with ball', val(t.possession_s, ' s')], ['Seconds per touch', val(t.seconds_per_touch)], !r.solo && ['Passes completed', t.passes],
        !r.solo && ['Passes received', t.passes_received], !r.solo && ['Assists', t.assists], ['Turnovers', t.turnovers]])),
      !r.solo && block('Rebounds and defence', kv([['Offensive rebounds', t.rebounds_offensive], ['Defensive rebounds', t.rebounds_defensive], ['Steals', t.steals], ['Blocks', t.blocks], ['Fouls', t.fouls], ['Screens', t.screens]])),
      has(t.zones_time) && block('Where the time went', bars(t.zones_time)),
      has(t.actions) && block('What they were doing', bars(t.actions)),
      ev.length > 0 && h('section', {class: 'panel wide'}, h('h2', {}, 'Mistakes and good plays'), ev.map(eventRow)),
      report && reportBlock(report, `/api/projects/${state.project.id}/players/${p.id}/report.html`)))
}

const reportItems = (name, items) => h('div', {class: 'stack'}, h('h3', {}, name), items.map(i => h('div', {}, h('b', {}, i.title), h('p', {class: 'muted'}, i.detail), i.drill && h('p', {}, `Drill: ${i.drill}`))))
const reportBlock = (x, link) => h('section', {class: 'panel wide stack'}, h('div', {class: 'row'}, h('h2', {class: 'grow'}, x.headline),
    h('a', {href: link, target: '_blank'}, 'Open to print or save as PDF'), h('a', {href: `${link}?download=true`}, 'Download report')), h('p', {}, x.summary),
  h('div', {class: 'cols'}, reportItems('Strengths', x.strengths), reportItems('To improve', x.improvements)), h('p', {class: 'muted small'}, `Limits: ${x.caveats}`))

const writing = {}  // 'video/player' -> the poll in progress
// The server writes the report in the background, since that takes longer than a browser
// keeps one request open. The page asks how it is going every two seconds.
async function writeReport(p) {
  const id = state.project.id
  await api('POST', `/projects/${id}/players/${p.id}/report`)
  toast('Writing the report. This can take a minute or two; you can keep using the page.')
  follow(id, p.id)
}

function follow(id, player) {
  const key = `${id}/${player}`
  if (writing[key]) return
  const button = () => document.getElementById(`report-${player}`) || {}
  const stop = text => { clearTimeout(writing[key]); delete writing[key]; Object.assign(button(), {disabled: false, textContent: 'Write coaching report'}); text && toast(text) }
  const check = async () => {
    let s
    try { s = await api('GET', `/projects/${id}/players/${player}/report`) } catch (e) { writing[key] = setTimeout(check, 4000); return }
    if (s.writing) {
      Object.assign(button(), {disabled: true, textContent: `Writing… ${s.seconds} s`})
      writing[key] = setTimeout(check, 2000)
      return
    }
    if (state.project?.id === id && s.report) { state.project.reports[player] = s.report; renderBelow() }
    stop(s.error || (s.report ? 'The coaching report is ready, at the bottom of the player\'s details.' : ''))
  }
  writing[key] = setTimeout(check, 0)
}

function editPlayer(p) {
  const r = state.project.result, name = h('input', {value: p.name}), number = h('input', {value: p.number}), hide = h('input', {type: 'checkbox'})
  const team = h('select', {}, ['A', 'B', ''].map(t => h('option', {value: t, selected: t === p.team}, t ? `Team ${t}` : 'None')))
  const merge = h('select', {}, h('option', {value: ''}, 'No'), r.players.filter(q => q.id !== p.id).map(q => h('option', {value: q.id}, title(q))))
  const edited = state.project.edited_players
  const d = dialog(h('form', {onsubmit: guard(async e => {
    e.preventDefault()
    const change = {name: name.value.trim(), number: number.value.trim(), team: team.value, ...(merge.value && {merge_into: merge.value}), ...(hide.checked && {hidden: true})}
    d.close()
    if (merge.value || hide.checked) state.selected.delete(p.id)
    if (merge.value) state.selected.add(merge.value)
    await sendEdit({players: {[p.id]: change}})
  })}, h('h2', {}, `Edit ${title(p)}`), h('div', {class: 'two'}, h('label', {}, 'Name', name), h('label', {}, 'Number', number), h('label', {}, 'Team', team)),
    h('label', {}, 'Same person as another player? Combine with', merge), h('label', {class: 'inline'}, hide, 'Not a player: remove from the analysis'),
    h('div', {class: 'row'}, h('button', {class: 'primary', tip: 'Save the changes'}, 'Save'), h('button', {type: 'button', tip: 'Close without changing anything', onclick: () => d.close()}, 'Cancel'),
      edited.length > 0 && h('button', {type: 'button', class: 'quiet', tip: 'Remove every name, number, merge and removal you made', onclick: guard(async () => {
        d.close()
        await sendEdit({players: Object.fromEntries(edited.map(i => [i, null]))})
      })}, 'Undo all player edits'))))
}

// ---------- teams ----------
const TEAM_ROWS = [['Players', t => t.players], ['Points', t => t.points], ['Field goals', t => made(t.fg)], ['Two-pointers', t => made(t.two)], ['Three-pointers', t => made(t.three)],
  ['Free throws', t => made(t.ft)], ['Effective FG%', t => val(t.efg, '%')], ['Points per shot', t => val(t.points_per_shot)], ['Open shots', t => made(t.open)], ['Contested shots', t => made(t.contested)],
  ['Passes completed', t => t.passes], ['Assists', t => t.assists], ['Offensive rebounds', t => t.rebounds_offensive], ['Defensive rebounds', t => t.rebounds_defensive],
  ['Steals', t => t.steals], ['Blocks', t => t.blocks], ['Turnovers', t => t.turnovers], ['Fouls', t => t.fouls], ['Screens', t => t.screens],
  ['Mistakes', t => t.mistakes], ['Good plays', t => t.good_plays], ['Time with ball', t => val(t.possession_s, ' s')], ['Distance run', t => val(t.distance_m, ' m')], ['Top scorer', t => t.top_scorer ? nameOf(t.top_scorer) : '–']]

function teamsTab() {
  const r = state.project.result, ids = Object.keys(r.team_stats), shown = ids.filter(t => state.teams.has(t))
  const pick = t => { state.teams.has(t) ? state.teams.delete(t) : state.teams.add(t); renderBelow() }
  const head = t => h('span', {class: 'row', style: 'gap:6px'}, h('i', {class: 'dot', style: `background:var(--${t.toLowerCase()});margin:0`}), teamName(r, t))
  const unknown = r.shots.filter(q => !q.player && q.result !== 'unclear').length
  return h('div', {}, h('div', {class: 'chips'}, ids.map(t => h('button', {class: 'chip', 'aria-pressed': String(state.teams.has(t)),
      tip: 'Click to show or hide this team. With both shown, they are compared side by side.', onclick: () => pick(t)}, head(t)))),
    !shown.length && h('p', {class: 'muted'}, 'Select a team for its statistics, or both to compare them.'),
    shown.length > 0 && h('section', {class: 'panel', style: 'margin-bottom:12px'}, h('h2', {}, shown.length > 1 ? 'Comparison' : teamName(r, shown[0])),
      h('div', {class: 'scroll'}, h('table', {}, h('thead', {}, h('tr', {}, h('th', {}, ''), shown.map(t => h('th', {class: 'n'}, head(t))))),
        h('tbody', {}, TEAM_ROWS.map(([name, f]) => h('tr', {}, h('td', {}, name), shown.map(t => h('td', {class: 'n'}, String(f(r.team_stats[t])))))))))),
    shown.length === 1 && Object.keys(r.team_stats[shown[0]].by_zone).length > 0 && h('section', {class: 'panel', style: 'margin-bottom:12px'}, h('h2', {}, 'By zone'), splitTable('Zone', r.team_stats[shown[0]].by_zone)),
    h('p', {class: 'muted small'}, `Team figures add up the players of each team${unknown ? `; ${unknown} shot${unknown === 1 ? '' : 's'} with no known shooter count for neither` : ''}. Correct a player's team with Edit player.`))
}

// ---------- events and shots ----------
const eventRow = e => h('div', {class: 'event-row'}, h('button', {class: 'num', tip: 'Go to this moment in the video', onclick: () => state.view.seek(e.time - .5)}, clock(e.time)),
  h('div', {}, h('div', {class: 'row'}, h('span', {class: `tag ${e.type === 'mistake' ? 'warn' : ''}`}, words(e.type)), h('b', {}, e.title),
    h('span', {class: 'muted'}, nameOf(e.player) + (e.other_player ? ` → ${nameOf(e.other_player)}` : '')), e.source === 'measured' && h('span', {class: 'muted small'}, 'measured')), h('p', {class: 'muted'}, e.detail)))

function eventsTab() {
  const ev = state.project.result.events
  return h('section', {class: 'panel'}, ev.length ? ev.map(eventRow) : h('p', {class: 'muted'}, 'No events were noted.'))
}

function shotsTab() {
  const r = state.project.result
  if (!r.shots.length) return h('p', {class: 'note'}, r.calibration.rims.length ? 'No shots were found in this part of the video.' : 'No rim was found. Mark it in Court setup to detect shots.')
  const edit = (q, change) => guard(sendEdit)({shots: {[q.key]: change}})
  return h('section', {class: 'panel scroll'}, h('table', {}, h('thead', {}, h('tr', {}, ['Time', 'Player', 'Result', 'Type', 'Zone'].map(x => h('th', {}, x)),
    ['Distance', 'Release', 'Entry'].map(x => h('th', {class: 'n'}, x)), h('th', {}, 'What was seen'), h('th', {}, ''))),
    h('tbody', {}, r.shots.map(q => h('tr', {}, h('td', {}, h('button', {class: 'num', tip: 'Go to this shot in the video', onclick: () => state.view.seek(q.time - 1)}, clock(q.time))),
      h('td', {}, h('select', {'aria-label': 'Shooter', onchange: e => edit(q, {player: e.target.value})}, h('option', {value: '', selected: !q.player}, 'Unknown'), r.players.map(p => h('option', {value: p.id, selected: p.id === q.player}, title(p))))),
      h('td', {}, h('select', {'aria-label': 'Result', onchange: e => edit(q, {result: e.target.value})}, ['made', 'missed', 'unclear'].map(x => h('option', {value: x, selected: x === q.result}, x))),
        q.disputed && h('div', {class: 'tag warn', tabindex: 0, tip: 'The model and the measured ball path disagree'}, 'check'),
        q.unchecked && h('div', {class: 'tag warn', tabindex: 0, tip: 'The model could not be asked about this shot; the result comes from the ball path alone'}, 'not checked')),
      h('td', {}, words(q.type)), h('td', {}, val(q.zone)), h('td', {class: 'n'}, val(q.distance, ' m')), h('td', {class: 'n'}, val(q.arc?.release_angle, '°')), h('td', {class: 'n'}, val(q.arc?.entry_angle, '°')),
      h('td', {class: 'muted'}, [q.evidence, q.form_note].filter(Boolean).join(' ')), h('td', {}, h('button', {class: 'quiet', tip: 'Remove this from the shots and the statistics', onclick: () => edit(q, {deleted: true})}, 'Not a shot')))))))
}

// ---------- court setup ----------
function courtTab() {
  const c = state.project.result.calibration
  state.setup ||= {court: c.court, points: c.points.map(p => ({...p})), rims: c.rims.map(p => ({...p})), active: null, centre: null, dirty: false}
  const u = state.setup, spec = state.courts[u.court], W = spec.width, redraw = () => { renderBelow(); state.view.draw() }
  state.view.screen.classList.toggle('placing', !!u.active)
  const choose = n => { u.active = n; u.centre = null; redraw() }
  const rimButton = side => h('button', {'aria-pressed': String(u.active === `rim:${side}`), tip: `Mark the ${side} rim: click its centre in the video, then the edge of the ring`, onclick: () => choose(`rim:${side}`)}, `${side === 'left' ? 'Left' : 'Right'} rim${u.rims.some(q => q.side === side) ? ' ✓' : ''}`)
  const svg = courtSvg({...spec, rims: {}}, {label: 'Court landmarks', extra: Object.entries(spec.landmarks).map(([n, [x, y]]) =>
    s('g', {class: 'lm', role: 'button', tabindex: 0, 'aria-label': words(n), onclick: () => choose(n), onkeydown: e => e.key === 'Enter' && choose(n)}, s('title', {}, words(n)),
      s('circle', {cx: x, cy: W - y, r: .7, fill: 'transparent'}),
      s('circle', {cx: x, cy: W - y, r: .3, fill: u.active === n ? '#fff' : u.points.some(p => p.name === n) ? '#19d3ae' : '#0b1016', stroke: '#19d3ae', 'stroke-width': .1})))})
  const status = c.ok ? `Calibrated: ${c.quality} fit, average error ${c.error_px} px.` : c.problems.length ? `Not used: ${c.problems.join('; ')}.` : c.n_points ? 'These points do not give a consistent camera position yet.' : 'No court points yet.'
  return h('div', {class: 'cols'}, h('section', {class: 'panel stack'}, h('h2', {}, 'Court setup'), h('p', {}, status),
    c.dropped.length > 0 && h('p', {class: 'muted small'}, `Left out because they did not fit: ${c.dropped.map(words).join(', ')}.`),
    h('label', {}, 'Court type', h('select', {onchange: e => { u.court = e.target.value; u.dirty = true; redraw() }}, Object.entries(state.courts).map(([k, q]) => h('option', {value: k, selected: k === u.court}, q.name)))),
    h('p', {class: 'muted'}, 'Mark the rim: click its centre, then its edge. Then click a dot on the court drawing and the same spot on the floor in the video. The rim and three well spread floor points are the minimum; more make it steadier. Drag a point to correct it. The bottom edge of the drawing is the sideline nearest the camera.'),
    h('div', {class: 'row'}, rimButton('left'), rimButton('right')),
    u.active && h('p', {class: 'note'}, !u.active.startsWith('rim:') ? `Click "${words(u.active)}" in the video.` : u.centre ? 'Now click the left or right edge of the ring.' : 'Click the centre of the ring in the video.'),
    h('div', {class: 'row'}, h('button', {class: 'primary', disabled: !u.dirty, onclick: guard(async () => {
      await sendEdit({calibration: {court: u.court, points: u.points, rims: u.rims}})
      toast('Court updated. If you moved a rim, analyse again so new shots can be judged: unchanged requests are free.')
    }), tip: 'Use these points to place the court'}, 'Apply'), h('button', {tip: 'Go back to the points as they were', onclick: () => { state.setup = null; redraw() }}, 'Undo changes'),
      h('button', {tip: 'Forget your points and use those the AI found', onclick: guard(() => sendEdit({calibration: null}))}, 'Use automatic'),
      h('button', {class: 'quiet', tip: 'Remove all court points, to start again', onclick: () => { u.points = []; u.dirty = true; redraw() }}, 'Clear points'))),
    h('section', {class: 'panel'}, svg, h('div', {class: 'legend'}, h('span', {}, h('i', {class: 'dot', style: 'background:#19d3ae'}), 'placed'), h('span', {}, 'Click a placed dot to set it again'))))
}

// With a moving camera a point belongs to the frame it was placed in.
const onScreen = p => state.project.result.calibration.static || p.frame === state.view.frame()

export function drawSetup(ctx, px) {
  const u = state.setup
  ctx.font = `600 ${12 * px}px system-ui`
  for (const p of u.points.filter(onScreen)) {
    ctx.fillStyle = '#19d3ae'; ctx.strokeStyle = '#0b1016'; ctx.lineWidth = 2 * px
    ctx.beginPath(); ctx.arc(p.x, p.y, 6 * px, 0, 7); ctx.fill(); ctx.stroke()
    ctx.lineWidth = 3 * px; ctx.strokeText(words(p.name), p.x + 9 * px, p.y - 6 * px)
    ctx.fillStyle = '#fff'; ctx.fillText(words(p.name), p.x + 9 * px, p.y - 6 * px)
  }
  ctx.strokeStyle = ctx.fillStyle = '#ffd24a'; ctx.lineWidth = 2 * px
  for (const q of u.rims.filter(onScreen)) { ctx.beginPath(); ctx.ellipse(q.x, q.y, q.w / 2, q.w / 7, 0, 0, 7); ctx.stroke() }
  const d = state.project.result.calibration.rim_doubt
  if (d && state.project.result.calibration.static) {  // where the ball's path puts the rim
    ctx.save(); ctx.setLineDash([5 * px, 4 * px]); ctx.beginPath(); ctx.ellipse(d.x, d.y, d.w / 2, d.w / 7, 0, 0, 7); ctx.stroke(); ctx.restore()
    ctx.fillText('suggested', d.x + d.w / 2 + 6 * px, d.y + 4 * px)
  }
  if (u.centre) { ctx.beginPath(); ctx.arc(...u.centre, 4 * px, 0, 7); ctx.fill() }
}

export function setupPointer(e, px, py) {
  const u = state.setup, view = state.view, x = +px.toFixed(1), y = +py.toFixed(1), frame = view.frame()
  view.video.pause()
  if (!u.active) {
    const reach = 14 * state.project.video.width / view.canvas.getBoundingClientRect().width
    const near = [...u.points, ...u.rims].filter(onScreen).find(p => Math.hypot(p.x - x, p.y - y) < reach)
    if (!near) return
    // The same spot read in other frames would outvote the correction.
    u.points = u.points.filter(p => p === near || !near.name || p.name !== near.name)
    u.rims = u.rims.filter(p => p === near || !near.side || p.side !== near.side)
    view.canvas.setPointerCapture(e.pointerId)
    view.canvas.onpointermove = m => { const [a, b] = view.toVideo(m); near.x = +a.toFixed(1); near.y = +b.toFixed(1); u.dirty = true; view.draw() }
    view.canvas.onpointerup = () => { view.canvas.onpointermove = view.canvas.onpointerup = null; renderBelow() }
    return
  }
  if (u.active.startsWith('rim:')) {
    if (!u.centre) { u.centre = [x, y]; renderBelow(); return view.draw() }
    const [cx, cy] = u.centre, side = u.active.slice(4), w = 2 * Math.hypot(x - cx, y - cy)
    if (w < 6) return toast('Click the edge of the ring, a little away from its centre.')
    u.rims = u.rims.filter(q => q.side !== side).concat({frame, side, x: cx, y: cy, w: +w.toFixed(1)})
    u.centre = null
  } else u.points = u.points.filter(p => p.name !== u.active).concat({frame, name: u.active, x, y})
  u.active = null
  u.dirty = true
  renderBelow()
  view.draw()
}
