# Dispatch-Recovery 0.21 (P0.1–P0.4)

Stand 25.10.2026, Claude. Behebt die drei in `work/handoff-2026-10-25/server-audit.md`
reproduzierten Fehler und den System-Python-Importfehler. Keine Schutzdatei aus
`tests/protected-v08.json` wurde verändert; `ApprovalDB` (security.py) setzt
`executing` beim Neustart weiterhin auf `unbekannt_nach_abbruch` und führt nie
automatisch erneut aus.

## Neuer Ablauf von `DispatchUSD.execute`

1. `Queue.submit(..., request=rid, publish=False)` fügt Job **und** Bindung
   `job_requests(request → job)` in **einer** SQLite-Transaktion ein. Zustand
   `prepared` – von `Queue.claim` nicht abrufbar. Wiederholtes Submit mit
   derselben Request-ID liefert denselben Job (keine Duplikate).
2. Receipt atomar schreiben (vorhandener Receipt muss exakt übereinstimmen).
3. Unter `approvals.lock`: gespeicherte Besitzersteuerung anwenden, dann
   `Queue.publish(job)` (`prepared → queued`; ein bereits `cancelled` Job bleibt
   gekündigt).
4. `ApprovalDB.finish` (unverändert in security.py).

## Fehlermatrix

| Abbruch nach | Queue-Zustand | Stop nach Neustart (`unbekannt_nach_abbruch`) |
| --- | --- | --- |
| vor Submit | kein Job, keine Bindung | `state=never_published` – nachweislich nie veröffentlicht |
| Submit, vor Receipt | `prepared` (nicht claimbar) | Bindung gefunden → `cancelled` |
| Receipt, vor Lock | `prepared` | Receipt+Bindung (müssen übereinstimmen) → `cancelled` |
| Publish, vor Finish | `queued`/`leased` | → `cancelled`; Worker erfährt Stop über `renew` |
| Altjob ohne Bindung (vor 0.21 erzeugt) | `queued`/`leased` | `requires_inspection` – nichts wird verändert |

Ein Stop während laufender Ausführung wird weiterhin dauerhaft gespeichert
(`awaiting_dispatch_commit`) und vor der Veröffentlichung angewendet; ein
dazwischen liegender Claim ist durch `prepared` ausgeschlossen.

`run`/`pause` für geschlossene Anträge bleiben abgewiesen – kein Resume, kein
neuer Auftrag. Jeder Recovery-Stop wird als `worker_control_stop_recovered`
auditiert und prüft Empfänger, Konfiguration, Schritte, Batch, Akkumulation,
Daten-/Initialisierer-SHA und Trainingseinstellungen gegen die Freigabe.

## Client (`learner_dispatch.control_attempt`)

`confirmed: true` nur bei nachgewiesener Wirkung (`confirmed_effect`):
Stop → `cancelled`/terminal, `abgelehnt` oder `never_published`; Pause/Run →
`controlled` mit passendem Live-Zustand; Staging-Abort → `aborted`/`missing`.
`awaiting_dispatch_commit`, `unbekannt_nach_abbruch` und `requires_inspection`
bleiben unbestätigt und werden nur für denselben Request wiederholt; die
letzten beiden setzen `requires_inspection`. Ist ein früherer Stop unbestätigt,
verweigert der Lernlauf einen neuen Remoteversuch, statt einen zusätzlichen
Dispatch zu erzeugen.

## Staging (`training.stage.begin`)

`begin` baut den Eintrag unter `.preparing-<job>` vollständig auf (Manifest,
leere Nutzdateien, `state.json`) und veröffentlicht ihn per atomarem `rename`.
Reste eines Abbruchs (`.preparing-*` oder Alt-Ordner ohne `state.json`) werden
beim nächsten gesperrten Zugriff nach `usd/dispatch-staging-quarantine/<job>-<ns>`
verschoben – **erhalten, nicht gelöscht**. Zulässig sind nur Manifest,
`state.json`, deklarierte **leere** Nutzdateien und `atomic_write`-Temporärdateien;
alles andere (Bytes, Symlinks, Hardlinks, fremde Namen) wird abgewiesen und
verlangt administrative Prüfung. Höchstens 64 Quarantäneeinträge. `status`/`abort`
melden `quarantined_incomplete`. Quoten (32 MiB, 4 aktiv, 16 gespeichert,
128 MiB) unverändert.

## Torch-freie Prüfung (P0.4)

`ugin/modelconfig.py` enthält `ModelConfig`, `GraphConfig`, `configuration`,
`Limits`, `describe` und die Tokenkonstanten ohne Torch-Import. `modelcore`,
`graphmodel` und `modeltypes` re-exportieren dieselben Objekte (Importnamen
kompatibel); `build_model` lädt Torch erst beim Modellbau. Training, Queue und
Bundleprüfung verwenden damit dieselbe maßgebliche Validierung.

## Belege

- `tests/test_torchfree_validation.py` – echtes `/usr/bin/python3` ohne Torch:
  realer Datensatz, Transformer- und Graph-Initialbundle, Submit, Abweisung
  falscher Formen/Graphen/Kontext, Torch-Import blockiert.
- `tests/test_dispatch_recovery021.py` – Abbruch vor Submit, nach Submit/vor
  Receipt, nach Receipt/vor Finish, Altjob, Duplikatschutz, Clientbestätigung.
- `tests/test_staging_recovery021.py` – Abbruch nach jedem Erzeugungsschritt,
  Alt-Ordner, Temporärdatei, Bytes/Symlink/Hardlink abgewiesen, Quarantänegrenze.
- `work/v021/server-repro-after.json` – das ursprüngliche Codex-Repro
  (nur die Dateiliste auf den Quarantäneort angepasst): kein Claim trotz Stop,
  beide Abbruchfälle nach Neustart `cancelled`, neuer Upload funktioniert.

Offen bleibt (P1.3): Ergebnisupload kann bei gleichzeitigem Pause/Stop eine
nicht gebuchte Quarantänedatei hinterlassen.
