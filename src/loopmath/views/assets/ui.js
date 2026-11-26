'use strict';
// loopmath ui: draws a page of `loopmath ui` from the data inside it. It formats the numbers it is given and works
// out none: each number comes from the store's documents or from the answer of describe. A value that is not known
// shows as unknown, never as 0.
(() => {
  const { esc, fmt } = LM;
  const main = document.getElementById('ui');
  if (!main) return;
  const page = main.dataset.page, D = LM.data();

  const known = v => v !== null && v !== undefined;
  const unknown = '<span class="m">unknown</span>', none = '<span class="m">none</span>';
  const n = v => typeof v === 'number' ? esc(fmt.x(v)) : unknown;
  const usd = v => typeof v === 'number' ? esc(fmt.usd(v)) : unknown;
  const int = v => typeof v === 'number' ? esc(fmt.int(v)) : unknown;
  const pct = v => typeof v === 'number' ? esc(fmt.pct(v, 1)) : unknown;
  const text = v => known(v) && v !== '' ? esc(v) : none;
  const yes = v => v === true ? 'yes' : v === false ? 'no' : unknown;
  const list = xs => Array.isArray(xs) && xs.length ? xs.map(x => esc(typeof x === 'string' ? x : JSON.stringify(x))).join(', ') : none;
  const range = x => x ? `${n(x.mean)} <span class="rng-t">(${n(x.lo)} to ${n(x.hi)})</span>` : unknown;
  const usdRange = x => x ? `${usd(x.mean)} <span class="rng-t">(${usd(x.lo)} to ${usd(x.hi)})</span>` : unknown;
  const chips = p => p && Object.keys(p).length
    ? Object.entries(p).map(([k, v]) => `<span class="chip">${esc(k)}=${esc(typeof v === 'string' ? v : JSON.stringify(v))}</span>`).join(' ')
    : none;
  const badge = (on, word, cls) => on ? ` <span class="badge ${cls || ''}">${esc(word)}</span>` : '';
  const H = (t, num) => ({ t, num: !!num });
  const table = (heads, rows, empty) => rows.length
    ? `<div class="tablescroll"><table><thead><tr>${heads.map(h => `<th${h.num ? ' class="num"' : ''}>${esc(h.t)}</th>`).join('')}</tr></thead>`
      + `<tbody>${rows.map(r => `<tr>${r.map((c, i) => `<td${heads[i].num ? ' class="num"' : ''}>${c}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`
    : `<p class="empty">${esc(empty || 'none')}</p>`;
  const kv = pairs => `<dl class="kv">${pairs.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${v}</dd>`).join('')}</dl>`;
  const panel = (title, body, note) => `<section class="panel"><h2>${esc(title)}${note ? ` <span class="m small">${esc(note)}</span>` : ''}</h2>${body}</section>`;
  const short = s => known(s) ? `<span class="mono" title="${esc(s)}">${esc(String(s).slice(0, 19))}</span>` : none;

  // What every page has.
  const top = (title, lede) => `<header class="top"><h1><span class="k">loopmath</span> ${esc(title)}</h1><p class="lede">${esc(lede)}</p></header>`;
  const asOf = a => !a ? '' : panel('state of the log', kv([['log', short(a.log)], ['prices', short(a.prices)], ['software', text(a.software)],
    ['files', (a.files || []).length ? a.files.map(f => `${esc(f.name)} <span class="m">${int(f.lines)} lines</span>`).join(', ') : none]]),
  'every number on this page is of this state');
  const warnings = ws => panel('warnings', (ws || []).length
    ? `<ul>${ws.map(w => `<li class="warn" data-code="${esc(w.code)}">${esc(w.text)}${w.hint ? ` <span class="m">${esc(w.hint)}</span>` : ''}</li>`).join('')}</ul>`
    : '<p class="empty">none</p>');

  // The answer of describe, member by member.
  const head = A => panel('answer', kv([['experiment', A.experiment === null ? 'everything in the log' : text(A.experiment)],
    ['goal', text(A.goal)], ['fit', A.fit ? `${text(A.fit.engine)}, ${text(A.fit.kind)}` : none], ['answer', short(A.id)]]));
  const candidates = cs => panel('candidates', table(
    [H('candidate'), H('parts'), H('quality'), H('cost per run'), H('own runs', 1), H('priced runs', 1), H('not asked for', 1), H('sure'), H('misfit')],
    (cs || []).map(c => [`${esc(c.name)}${badge(c.base, 'base', 'mark')}${badge(c.listed === false, 'not listed', 'rej')}`, chips(c.parts),
      range(c.quality), usdRange(c.cost_usd), int(c.own_runs), int(c.priced_runs), int(c.not_asked_runs), n(c.sure), text(c.misfit)]),
    'no candidate'), 'each mean with its range');
  const frontier = f => !f ? '' : panel('cost and quality', table(
    [H('candidates'), H('cost per run', 1), H('quality', 1), H('on the frontier'), H('chance on the frontier', 1)],
    (f.points || []).map(p => [list(p.names), usd(p.cost_usd), n(p.quality), yes(p.on_frontier), pct(p.p_frontier)]), 'no point')
    + (f.no_cost && f.no_cost.length ? `<p class="note">No known cost: ${list(f.no_cost)}</p>` : ''));
  const byName = (title, rows, key, names, extra) => !(rows || []).length ? '' : panel(title, table(
    [H(key), ...names.map(x => H(x, 1)), ...(extra ? [H(extra)] : [])],
    rows.map(r => [esc(r[key]), ...names.map(x => n((r.means || {})[x])), ...(extra ? [yes(r.held_back)] : [])])), 'the mean quality of each candidate');
  const names = A => [...new Set((A.candidates || []).map(c => c.name).concat(...(A.tasks || []).map(t => Object.keys(t.means || {}))))];
  const effects = ps => !(ps || []).length ? '' : panel('parts', table(
    [H('part'), H('value'), H('effect', 1), H('sd', 1), H('low', 1), H('high', 1)],
    ps.map(p => [esc(p.part), esc(typeof p.value === 'string' ? p.value : JSON.stringify(p.value)), n(p.effect), n(p.sd), n(p.lo), n(p.hi)])),
  'what each value of a part adds to quality');
  const lost = ls => !(ls || []).length ? '' : panel('where candidates lose', table(
    [H('candidate'), H('by'), H('where'), H('lost', 1)], ls.map(l => [esc(l.candidate), esc(l.by), esc(l.where), n(l.lost)])));
  const restsOn = r => {
    if (!r) return '';
    const cs = Object.entries(r.candidates || {}), es = Object.entries(r.experiments || {});
    const counts = Object.entries(r).filter(([k]) => k !== 'candidates' && k !== 'experiments');
    return panel('what the numbers rest on',
      (cs.length ? table([H('candidate'), H('own runs', 1), H('priced runs', 1), H('not asked for', 1), H('pooled with'), H('prior only')],
        cs.map(([k, c]) => [esc(k), int(c.own_runs), int(c.priced_runs), int(c.not_asked_runs), list(c.pooled_with), yes(c.prior_only)])) : '')
      + (es.length ? table([H('experiment'), ...Object.keys(es[0][1]).map(k => H(k, 1))], es.map(([k, e]) => [esc(k), ...Object.keys(es[0][1]).map(x => int(e[x]))])) : '')
      + kv(counts.map(([k, v]) => [k, int(v)])), 'runs, by how they count');
  };
  const secondLook = s => !s ? '' : panel('second look', s.raw === null || s.raw === undefined
    ? `<p class="note">${text(s.why)}</p>`
    : kv([['candidate', text(s.candidate)], ['over', text(s.base)], ['best of', int(s.candidates)], ['scores', n(s.raw)],
      ['belief', range(s.belief)], ['shrunk', s.shrunk ? range(s.shrunk) : `${unknown}: ${text(s.why)}`]])
      + (s.few ? '<p class="note">With so few candidates this rests on the model\'s own prior.</p>' : ''), s.note);
  const experiments = es => !(es || []).length ? '' : panel('experiments', table(
    [H('experiment'), H('goal'), H('runs', 1)], es.map(e => [esc(e.id), text(e.goal), int(e.runs)])));
  const money = (spent, budget) => panel('spent and left', kv([
    ['runs', spent ? usd(spent.runs_usd) : unknown], ['judging', spent ? usd(spent.judging_usd) : unknown],
    ['runs with no known dollars', spent ? int(spent.unknown) : unknown],
    ['budget', budget ? `${known(budget.runs) ? int(budget.runs) + ' runs' : 'no cap on runs'}, ${known(budget.usd) ? usd(budget.usd) : 'no cap on dollars'}` : none],
    ['left', budget ? `${known(budget.runs_left) ? int(budget.runs_left) + ' runs' : 'no cap on runs'}, ${known(budget.usd_left) ? usd(budget.usd_left) : 'no cap on dollars'}` : none]]),
  'unknown dollars are not counted as 0');
  const decisions = ds => panel('decisions', table(
    [H('decision'), H('did'), H('experiment'), H('candidate'), H('by'), H('at'), H('against the answer'), H('overruled by')],
    (ds || []).map(d => [short(d.id), esc(d.did), text(d.experiment), text(d.candidate), text(d.by), esc(fmt.dt(d.at)), yes(d.against), text(d.overruled_by)]),
    'no decision yet'));
  const said = s => {
    if (!s) return none;
    if ('verdict' in s) {
      const sure = s.held_back ? 'read on held back tasks, which show no numbers' : `sure ${n(s.sure)}`;
      return `${esc(s.verdict)}${known(s.candidate) ? ' ' + esc(s.candidate) : ''}, ${sure}${s.against ? '; the decision went against it' : ''}`;
    }
    return `${int(s.runs)} runs planned at ${usd(s.price_usd)}, predicted quality ${n(s.predicted)}`;
  };
  const later = l => {
    if (!l) return none;
    if (Array.isArray(l)) {
      return l.length ? l.map(c => `<div>${esc(c.candidate)} against ${esc(c.versus)}: quality ${n(c.quality)} to ${n(c.versus_quality)}, `
        + `cost ${usd(c.cost_usd)} to ${usd(c.versus_cost_usd)}, on ${text(c.tasks)} of the ${text(c.on)}, ${int(c.runs)} and ${int(c.versus_runs)} runs, `
        + `${int(c.not_asked_runs)} not asked for</div>`).join('') : none;
    }
    return `${int(l.made)} made, ${int(l.scored)} scored, cost ${usd(l.usd)}`
      + (l.unknown_usd ? `, ${int(l.unknown_usd)} runs with no dollars or not made` : '')
      + (l.compared ? `; predicted quality ${n(l.predicted)} was ${n(l.quality)} over ${int(l.compared)} runs` : '');
  };
  const wasRight = w => {
    if (!w) return '';
    const s = w.summary || {};
    return panel('was loopmath right', kv([['claims that held', int(s.held)], ['claims that did not', int(s.did_not_hold)],
      ['cannot be said', int(s.not_known)], ['takes', int(s.takes)], ['planned', usd(s.planned_usd)], ['cost', usd(s.usd)],
      ['runs compared', int(s.runs)], ['predicted quality', n(s.predicted)], ['quality', n(s.quality)]])
      + table([H('decision'), H('experiment'), H('did'), H('the answer said'), H('today', 1), H('later runs'), H('held'), H('why')],
        (w.decisions || []).map(e => [short(e.decision), text(e.experiment), esc(e.did), said(e.said), n(e.now), later(e.later), yes(e.held), text(e.why)]),
        'no decision yet'), 'each decision beside what the runs after it showed');
  };

  // The pages.
  function runs() {
    const rows = (D.runs || []).map(r => [esc(r.id), text(r.experiment), text(r.candidate), text(r.task), text(r.block),
      known(r.at) ? esc(fmt.dt(r.at)) : none, esc(r.status) + (r.replaces ? ` <span class="m">replaces ${esc(r.replaces)}</span>` : ''),
      usd(r.usd) + (r.usd_source ? ` <span class="m">${esc(r.usd_source)}</span>` : ''),
      r.counts ? list(r.counts) : none, r.used === null || r.used === undefined ? none : yes(r.used),
      r.chosen ? `by ${text(r.chosen.by)}` + (known(r.chosen.p) ? `, chance ${pct(r.chosen.p)}` : '') : none,
      (r.readings || []).length ? r.readings.map(x => `<div>${esc(x.name || '')}${x.criterion ? ' ' + esc(x.criterion) : ''}: ${n(x.value)}`
        + `${known(x.sd) ? ` <span class="m">sd ${n(x.sd)}</span>` : ''} <span class="m">${esc(x.judge || x.by || '')}</span></div>`).join('') : none]);
    return top('runs', D.experiment ? `The runs of ${D.experiment}, as the store holds them.` : 'Every run in the log, as the store holds it.')
      + panel('runs', table([H('run'), H('experiment'), H('candidate'), H('task'), H('block'), H('at'), H('status'), H('dollars'),
        H('how it counts'), H('the belief uses it'), H('chosen'), H('readings')], rows, 'no run yet'))
      + warnings(D.warnings) + asOf(D.as_of);
  }

  function belief(A) {
    const ns = names(A), num = A.numbers || {};
    return head(A) + candidates(A.candidates) + frontier(num.frontier) + byName('by task', A.tasks, 'task', ns, 'held back')
      + byName('by criterion', A.criteria, 'criterion', ns) + effects(A.parts) + lost(A.lost_where) + secondLook(num.second_look)
      + experiments(num.experiments)
      + (typeof num.runs === 'number' ? panel('runs of no experiment', `<p class="note">${int(num.runs)}</p>`) : '')
      + restsOn(A.rests_on) + money(A.spent, A.budget) + warnings(A.warnings) + asOf(A.as_of);
  }

  function report(A) {
    return head(A) + wasRight((A.numbers || {}).was_right) + decisions(A.decisions) + money(A.spent, A.budget)
      + warnings(A.warnings) + asOf(A.as_of);
  }

  function experiment() {
    const E = D.experiment || {}, A = D.describe || {};
    const rule = E.acceptance_rule ? `${text(E.acceptance_rule.name)}: ${text(E.acceptance_rule.definition)}` : none;
    const frame = panel('frame', kv([['experiment', text(E.id)], ['digest', short(E.digest)], ['goal', text(E.goal_text)],
      ['search tasks', list(E.tasks)], ['held back tasks', list(E.held_back)], ['held back used', text(E.held_back_use)],
      ['budget', E.budget ? `${known(E.budget.runs) ? int(E.budget.runs) + ' runs' : 'no cap on runs'}, ${known(E.budget.usd) ? usd(E.budget.usd) : 'no cap on dollars'}` : none],
      ['accepted when', rule], ['sure', n(E.sure)], ['runs before a verdict', int(E.min_runs)],
      ['criteria', (E.criteria || []).length ? E.criteria.map(c => `${esc(c[0])} <span class="m">weight ${n(c[1])}</span>`).join(', ') : none],
      ['task weights', (E.task_weights || []).length ? E.task_weights.map(c => `${esc(c[0])} <span class="m">${n(c[1])}</span>`).join(', ') : none],
      ['dollars per point', usd(E.usd_per_point)], ['dollars per minute', usd(E.usd_per_minute)], ['seed', int(E.seed)],
      ['defined at', known(E.at) ? esc(fmt.dt(E.at)) : none]]));
    const listed = panel('candidates as defined', table([H('candidate'), H('parts'), H('cost hint', 1), H('joined later')],
      (E.candidates || []).map(c => [`${esc(c.name)}${badge(c.base, 'base', 'mark')}`, chips(c.parts), usd(c.cost_hint_usd), yes(c.joined)])));
    const scoring = panel('scores and judges', table([H('score'), H('scale'), H('better')],
      (E.scoring || []).map(s => [esc(s.name), text(s.scale), text(s.better)]))
      + table([H('judge'), H('by'), H('score')], (E.judges || []).map(j => [esc(j.id), text(j.by), text(j.score)])));
    const refused = Object.entries(E.refused || {});
    const problems = (E.problems || []).length || refused.length ? panel('problems', kv([['problems', list(E.problems)],
      ['refused', refused.length ? refused.map(([k, v]) => `${esc(k)}: ${esc(typeof v === 'string' ? v : JSON.stringify(v))}`).join('<br>') : none]])) : '';
    return top('experiment', `${E.id}: its frame, what was spent and decided, and what the belief holds now.`)
      + frame + listed + scoring + problems + money(A.spent, A.budget) + decisions(A.decisions) + candidates(A.candidates)
      + warnings(A.warnings) + asOf(A.as_of);
  }

  const lede = A => A.experiment === null ? 'everything in the log' : A.experiment;
  const draw = {
    runs,
    belief: () => top('what the belief holds', `What the belief holds on ${lede(D)}, from the answer of describe.`) + belief(D),
    report: () => top('was loopmath right', `Each decision on ${lede(D)} beside what the runs after it showed, from the answer of describe.`) + report(D),
    experiment,
  }[page];
  main.innerHTML = (draw ? draw() : `<p class="empty">no page ${esc(page)}</p>`)
    + '<p class="foot">Made by loopmath ui. The page shows what the log holds and decides nothing.</p>';
  LM.autoSort();
})();
