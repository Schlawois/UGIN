# Prüfstand 0.10.0

## Neue ausführbare Funktionen

Automatische Auswahl zwischen den implementierten Suchverfahren, getrennt nach Weltart und Einstellungskontext. Wiederholte Validierungen können einen Wechsel oder späteren Rückwechsel auslösen. Die manuellen Ausgangswerte bleiben erhalten. Neustart, Abschalten, Kontextwechsel und Reset sind berücksichtigt. Das Schaltlabor beachtet jetzt auch das Abschalten des Regelgedächtnisses. [Bedienung und genaue Kriterien](AUSBAU-010.md).

## Echter Trainings- und Vergleichslauf

Eine temporäre Kandidatenkopie durchlief zwei Schalttrainingszyklen mit jeweils einem echten Gradientenupdate. Nach jedem Lauf verglich die neue Steuerung beide Strategien anhand identischer Gewichte, Regeln, Aufgaben und Suchbudgets. Die beiden Runden verwenden unterschiedliche Kandidatenstände; innerhalb jeder Runde sind die Bedingungen für beide Strategien gleich.

| Runde | Beam gelöst | Frontier gelöst | Beam-Aktionen | Frontier-Aktionen |
|---|---:|---:|---:|---:|
| Schaltvergleich 1, zwei Gruppen à vier Welten | 7/8 | 7/8 | 26 | 28 |
| Schaltvergleich 2, zwei Gruppen à vier Welten | 8/8 | 8/8 | 23 | 25 |
| Labyrinthvergleich, zwei Gruppen à zwei Welten | 0/4 | 0/4 | 16 | 16 |

Die Steuerung behielt in allen drei Vergleichen die bisherige Beam-Suche bei. Ein Wechsel war durch die gemessenen Ergebnisse nicht gerechtfertigt. Das ist kein neuer Kompetenzgewinn und kein positiver Nachweis eines realen Strategiewechsels. Die Auswahl-, Bestätigungs- und Rückwechselmechanik ist zusätzlich mit ausdrücklich synthetischen Messergebnissen geprüft.

Nach Neustart wurden die gespeicherte Entscheidung und die wirksamen Einstellungen geprüft. `Dynamik aus` stellte die manuellen Werte wieder her. Hauptmodell und Liefergewichte blieben unverändert. Die Testtemperatur wurde ausschließlich im temporären Testbackend auf 45 °C gesetzt. [Vollständiger realer Bericht](reports/v010/strategy-e2e.json).

## Automatisierte und technische Prüfungen

**245 verschiedene Tests bestanden ohne übersprungene Tests.** Die abschließende Statusdarstellung und ihre Aufrufer wurden zusätzlich mit 33 gezielten Tests geprüft. [Vollständige Suite](reports/v010/all-tests.log) · [abschließende Regression](reports/v010/final-regression.log).

Neue Tests prüfen unabhängige Bestätigungen, Ablehnung überlappender Prüfwelten, Rückwechsel, getrennte Weltarten, Vorrang manueller Einstellungen, veraltete Kontexte, Abschalten, Neustart und begrenzten Verlauf. Fehlende oder widersprüchliche Episoden, nichtendliche Schrittzahlen, Trainings-/versiegelte Daten, Stopp, Zeitablauf und geänderte Modelle verhindern die Auswahl. Eine Verbesserung in einer Gruppe darf keinen Rückschritt in der anderen verdecken. Ein ausgeschaltetes Schaltgedächtnis wird nicht abgefragt.

Der Brainprozess wurde über echte Unix-IPC gesteuert; paralleles Training wurde abgelehnt und Kandidaten nach Neustart geladen. Der Desktop wurde mit Tk/Xvfb gerendert und visuell geprüft. Diese Prüfungen laufen im Entwicklungsmodus unter derselben Benutzerkennung, nicht unter produktiv getrennten Dienstkonten.

Ruff E4/E7/E9/F/I und mypy mit check-untyped-defs bestehen für 41 Quellmodule. Python-3.10-Syntax und Shellsyntax sind geprüft. Die Schutzdateien der v08-Basis einschließlich Kern und Policy und der ursprüngliche Liefermodellhash sind unverändert. [Statische Einordnung](reports/v010/STATIC-REVIEW.md) · [Hashprüfung](reports/v010/model-unchanged.json).

Das frisch entpackte 0.10-Paket wurde lokal installiert. `Dynamik an` ließ sich daraus ausführen; die Dateitriage und sämtliche Paket-Prüfsummen wurden geprüft.

## Verbleibende Grenzen

Die Steuerung wählt zwischen zwei programmierten Verfahren; sie erfindet damit keine neuen Algorithmen. Die Kriterien und Merkmale sind vorgegeben. Wiederholte kleine Validierungsgruppen können irreführen. Bei fehlendem Vorteil oder Zeitablauf bleibt die bisherige Wahl bestehen. Neue Einstellungs- oder Datenkontexte erfordern eine erneute Bewertung.

Allgemeine Sprache und selbständige Forschung bleiben offen. Eine Übernahme ganzer Labor-Regelgedächtnisse in einen produktiven Gesamtagenten ist weiterhin nicht umgesetzt. Die sichere OS-Dienstkontentrennung auf dem Zielgerät bleibt ungetestet und nicht installiert. Aus der Forschungsplattform folgt keine garantierte Superintelligenz durch bloße Trainingsdauer.

Frühere Ergebnisse: [Abnahme 0.9](ABNAHME-v09.md).
