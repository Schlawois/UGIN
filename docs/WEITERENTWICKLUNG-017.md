# Weiterentwicklung nach 0.16.0: wiederaufnehmbare USD-Aufträge

Dieser Arbeitsstand ergänzt den Quellordner. Das bereits veröffentlichte ZIP 0.16.0 bleibt unverändert und enthält diese Änderungen nicht. Die Gesamtvision ist weiterhin nicht vollständig umgesetzt.

## Implementierter Ablauf

`ugin.dispatch_round` bereitet eine konkrete Trainingsübergabe vor und speichert ihren Zustand. Ein weiterer Aufruf stellt den USD-Antrag; spätere Aufrufe verfolgen denselben Antrag. Die unabhängige Admin-Freigabe mit Einmalcode bleibt erforderlich. Das Programm gibt sich selbst keine Freigabe.

`DispatchUSD` speichert nach erfolgreicher Auftragserstellung eine dauerhafte Zuordnung von Antrag zu Worker-Auftrag. Der bestehende `request.status`-Weg liefert diese Zuordnung erst nach den geerbten Identitäts-, Replay- und Eigentumsprüfungen. Zurückgegeben werden Auftragskennung, Empfänger und Warteschlangenstatus, keine Zugangsdaten oder privaten Dateipfade.

Zustände: `prepared`, `request_inflight`, `awaiting_approval`, `queued`, `running`, `quarantined`, `rejected`, `needs_inspection`.

- Ablehnung und Zeitablauf führen zum Ende dieses Auftrags, ohne automatischen Ersatzantrag.
- Bei einer verlorenen Antwort während der Antragstellung bleibt `request_inflight` erhalten. Ein erneuter Aufruf verlangt eine Prüfung durch den Besitzer; er erzeugt keinen weiteren Antrag.
- Eine nach einem Prozessabbruch verbliebene Sperrdatei wird nicht automatisch entfernt.
- Ein abgeschlossenes Worker-Ergebnis bleibt in Quarantäne. Der Ablauf lädt oder aktiviert das Modell nicht.
- Fehlt nach einer erfolgreichen Freigabe die Zuordnungsdatei, wird kein Auftrag geraten oder erneut gestartet.

## Verwendung

Mit Python aus der Trainingsumgebung im Projektordner, unter Verwendung eigener tatsächlicher Pfade:

```bash
python -m ugin.dispatch_round prepare \
  --root /pfad/zum/neuen/auftragsordner \
  --config-root /pfad/zur/ugin-config \
  --data /pfad/training.sqlite \
  --model-config /pfad/modell.json \
  --worker registrierter-worker \
  --steps 100

python -m ugin.dispatch_round advance \
  --root /pfad/zum/neuen/auftragsordner \
  --socket /pfad/zum/usd.sock
```

Der erste Befehl kopiert die konkreten Eingaben in den bestehenden Bereitstellungsbereich; ein optionales `--initializer` benennt ein Modellbundle. Der zweite Befehl führt genau einen Schritt aus. Nach der unabhängigen Freigabe können weitere Aufrufe den Verlauf abfragen. Die bestehenden OS-Identitätsregeln gelten: Ein Besitzerprozess erhält dadurch nicht automatisch die Rechte des Brain-Dienstkontos. In der Produktionsinstallation bleibt die Bereitstellung unter Root-Kontrolle. Worker-Registrierung und Serverstart erfolgen weiterhin über die vorhandene Netzwerkschnittstelle.

## Noch nicht verbunden

Die lokale Lernschleife erzeugt und übergibt noch nicht automatisch jede Runde an dieses Modul. Die Übertragung eines Quarantäneergebnisses zurück in die getrennte Modellprüfung ist ebenfalls noch offen. Das Modul schließt die Lücke bei dauerhafter Auftragsverfolgung, nicht die gesamte verteilte Lernschleife.

Eigenständig erfundene Forschungsgebiete samt verlässlichen Prüfverfahren, beliebige neue Modellarchitekturen und umfassendes semantisches Weltwissen sind dadurch nicht implementiert. Eine Garantie, dass ausschließlich weiteres Training zur gewünschten universellen KI führt, besteht nicht.

## Prüfung

**68 relevante Regressionstests bestanden** (60.373 Sekunden), einschließlich der fünf neuen Ablaufprüfungen. Zusätzlich bestanden neun gezielte Ablauf- und Schutzgrenzentests (mit Überschneidung). Ruff und Mypy bestehen für die geänderten Module. Kein erneuter Gesamtlauf aller Projektprüfungen in diesem Arbeitsstand. [Regression](reports/v017/regression.log), [gezielte Tests](reports/v017/dispatch-tests.log), [Schutzdateien](reports/v017/protected.json).

Die neuen Tests prüfen echte USD-Antrags-/Freigabeaufrufe innerhalb eines Testprozesses sowie Warteschlangen- und Neustartzustände. Die SÜU-Gesundheitsantwort ist dabei kontrolliert ersetzt. Der Abschluss eines Worker-Auftrags wird in diesen Ablaufprüfungen mit einem Testeintrag simuliert; die bestehenden Regressionstests prüfen zusätzlich den tatsächlichen lokalen HTTP-Workerpfad. Das ist keine Windows- oder Mehrrechnerabnahme.

Die 14 festgeschriebenen Schutzdateien bleiben unverändert. Geändert wurde das bereits vorhandene, vom Modell nicht editierbare Erweiterungsmodul `dispatch_service.py`; der neue Client verwendet dessen vorhandenen Freigabeweg.
