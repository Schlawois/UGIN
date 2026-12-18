"""Messwertgesteuerte Strategiewahl innerhalb vorhandener Planungsrechte.

Keine neuen Algorithmen oder Berechtigungen: zwei implementierte Suchverfahren,
getrennte Kontexte und wiederholte Vergleiche auf Validierungswelten.
"""
import time
from dataclasses import asdict, replace

from .common import Denied, digest

STRATEGIES = ('beam', 'frontier')


def context_key(physics, settings, source):
    if physics not in ('maze', 'switch'):
        raise Denied('Unbekannte Weltart für Lernsteuerung.')
    return digest({'physics': physics, 'settings': asdict(settings), 'source': source})


def effective_settings(store, physics, settings, source):
    if not settings.auto_strategy:
        return settings
    records = store.get_state('strategy_controller', {})
    record = records.get(physics, {}) if isinstance(records, dict) else {}
    if (isinstance(record, dict) and record.get('context') == context_key(physics, settings, source)
        and record.get('selected') in STRATEGIES):
        return replace(settings, plan_strategy=record['selected']).validate()
    return settings


def status(store, settings=None, source=None):
    records = store.get_state('strategy_controller', {})
    if not isinstance(records, dict):
        return {}
    result = {name: {k: row[k] for k in ('selected', 'pending', 'confirmations', 'reason', 'trials') if k in row}
              for name, row in records.items() if name in ('maze', 'switch') and isinstance(row, dict)}
    if settings is not None:
        for name, row in result.items():
            row['applicable'] = bool(settings.auto_strategy and records[name].get('context') == context_key(name, settings, source))
            row['effective_strategy'] = effective_settings(store, name, settings, source).plan_strategy
    return result


def checked_score(result, worlds, max_steps):
    if not isinstance(result, dict) or result.get('complete') is not True:
        return None
    n = len(worlds)
    if any(type(result.get(k)) is not int for k in ('planned', 'completed', 'solved')):
        return None
    episodes = result.get('episodes')
    if (result['planned'] != n or result['completed'] != n
        or not isinstance(episodes, list) or len(episodes) != n):
        return None
    solved, steps, successes = 0, 0, []
    for episode, world in zip(episodes, worlds):
        if (not isinstance(episode, dict) or episode.get('family') != world.family
            or episode.get('split') != 'validation'
            or episode.get('status') not in ('success', 'step_limit')
            or type(episode.get('steps')) is not int
            or not 1 <= episode['steps'] <= max_steps
            or (episode['status'] == 'step_limit' and episode['steps'] != max_steps)):
            return None
        steps += episode['steps']
        if episode['status'] == 'success':
            solved += 1
            successes.append(world.family)
    if result['solved'] != solved:
        return None
    return {'planned': n, 'solved': solved, 'steps': steps, 'successes': successes}


def better(before, after):
    if any(new['solved'] < old['solved'] for old, new in zip(before, after)):
        return False
    gain = sum(r['solved'] for r in after) - sum(r['solved'] for r in before)
    if gain >= 2:
        return True
    # Gleiche gelöste Aufgaben: mindestens zwei echte Aktionen einsparen.
    return (gain == 0 and all(a['successes'] == b['successes'] for a, b in zip(before, after))
            and sum(r['steps'] for r in before) - sum(r['steps'] for r in after) >= 2)


def compare(store, physics, settings, source, model_sha, groups, evaluate,
            stop=lambda: False, unchanged=lambda: True):
    current = effective_settings(store, physics, settings, source).plan_strategy
    report = {'selected': current, 'changed': False, 'complete': False, 'trials': {},
              'reason': 'Automatische Strategiewahl ausgeschaltet.'}
    if not settings.auto_strategy:
        return report
    if len(groups) != 2 or any(not 2 <= len(g) <= 12 for g in groups):
        raise Denied('Strategievergleich benötigt zwei Gruppen mit je 2–12 Welten.')
    worlds = [w for g in groups for w in g]
    if any(w.split != 'validation' for w in worlds):
        raise Denied('Strategievergleich darf nur Validierungswelten verwenden.')
    families = {w.family for w in worlds}
    if len(families) != len(worlds):
        report['reason'] = 'Überlappende Validierungsfamilien; keine Anpassung.'
        return report
    deadline = time.monotonic() + settings.strategy_seconds
    def interrupted():
        return stop() or time.monotonic() >= deadline
    trials = {}
    for strategy in (current, next(s for s in STRATEGIES if s != current)):
        scores = []
        for group in groups:
            if interrupted():
                report['reason'] = 'Vergleich unterbrochen oder Zeitbudget erreicht.'
                return report
            result = evaluate(group, replace(settings, plan_strategy=strategy), interrupted)
            score = checked_score(result, group, settings.max_steps)
            if score is None:
                report['reason'] = 'Unvollständige oder ungültige Vergleichsergebnisse.'
                return report
            scores.append(score)
        trials[strategy] = scores
    if interrupted() or not unchanged():
        report['reason'] = 'Stopp oder Ausgangsmodell/-daten während Vergleich verändert.'
        return report
    challenger = next(s for s in STRATEGIES if s != current)
    winner = challenger if better(trials[current], trials[challenger]) else current
    context = context_key(physics, settings, source)
    records = store.get_state('strategy_controller', {})
    records = records if isinstance(records, dict) else {}
    previous = records.get(physics, {})
    previous = previous if isinstance(previous, dict) and previous.get('context') == context else {}
    count = 0
    pending_families = set()
    reason = 'Bisherige Strategie erhalten; kein ausreichender Vorteil.'
    if winner != current:
        old_families = previous.get('pending_families', [])
        if (previous.get('pending') == winner and isinstance(old_families, list)
            and all(isinstance(f, str) for f in old_families)
            and type(previous.get('confirmations')) is int
            and 1 <= previous['confirmations'] < settings.strategy_confirmations):
            pending_families = set(old_families)
            count = previous['confirmations']
        if families & pending_families:
            reason = 'Vorteil wiederholt, aber Prüfwelten überlappen; keine zusätzliche Bestätigung.'
        else:
            count += 1
            pending_families |= families
            reason = 'Vorteil gemessen; unabhängige Bestätigungen sammeln.'
        if count >= settings.strategy_confirmations:
            current = winner
            count = 0
            pending_families = set()
            reason = 'Strategie nach wiederholtem Vergleich gewechselt.'
    compact_trials = {name: [{k: row[k] for k in ('planned', 'solved', 'steps')} for row in rows]
                      for name, rows in trials.items()}
    record = {'context': context, 'selected': current,
              'pending': winner if count else None, 'confirmations': count,
              'pending_families': sorted(pending_families), 'model_sha': model_sha,
              'reason': reason, 'trials': compact_trials}
    # Letzte Kontrolle vor dem Speichern. Die Rechte der Lernsoftware ändern sich nicht.
    if interrupted() or not unchanged():
        report['reason'] = 'Stopp oder Ausgangsstand vor Speicherung verändert.'
        return report
    records[physics] = record
    records = {k: v for k, v in records.items() if k in ('maze', 'switch')}
    store.set_state('strategy_controller', records)
    report.update(selected=current, changed=current != report['selected'], complete=True,
                  reason=reason, trials=compact_trials, pending=record['pending'], confirmations=count)
    history = store.get_state('strategy_history', [])
    history = history if isinstance(history, list) else []
    store.set_state('strategy_history', (history + [dict(report, physics=physics)])[-16:])
    store.event('strategy_comparison', dict(report, physics=physics))
    return report
