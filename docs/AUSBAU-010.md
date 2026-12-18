# Ausbau 0.10: Dynamische Lernsteuerung pro Weltart

## Bedienung

```text
Dynamik an
Lernsteuerung
Schaltlabor starten
```

`Dynamik an` aktiviert automatische Größenanpassung und automatische Strategiewahl. Das Training beginnt erst mit dem jeweiligen Startbefehl. `Dynamik aus` schaltet beide Automatiken ab; die manuell eingestellten Werte gelten wieder. Bestehende Einstellungen werden beim Versionswechsel nicht stillschweigend aktiviert. Das Beispielprofil `config/worldlab-dynamic.json` enthält beide Automatiken.

```text
Weltlabor einstellen: {"auto_strategy":true,"strategy_seconds":10,"strategy_confirmations":2}
Weltlabor einstellen: {"use_memory":false}
```

Die Strategievergleiche haben ein eigenes Zusatzbudget von standardmäßig zehn Sekunden je abgeschlossenem Laborlauf, einstellbar von zwei bis dreißig Sekunden. Jede einzelne Planung behält die vorhandenen Grenzen für Tiefe, Breite und Zahl der Vorhersagen. Temperaturkontrolle, Abbruch und Daten-/Modellgrenzen gelten weiter. Zeitgrenzen sind kooperative Laufzeitprüfungen; sie ersetzen keine OS-Ressourcenbegrenzung.

## Was UGIN selbst anpassen kann

Nach einem gespeicherten Laborkandidaten vergleicht die Lernsteuerung die implementierten Suchverfahren `beam` und `frontier`. Sie verwendet dabei denselben Kandidaten, dieselben gelernten Regeln, dieselben Validierungsaufgaben und dieselben Suchbudgets. Verglichen wird im Labyrinth der adaptive Planungsmodus; reine neuronale Politik erhält dadurch keine Suchfähigkeiten. Die Schaltwelt besitzt eine eigene Strategieentscheidung.

Die alternative Strategie darf in keiner der beiden Validierungsgruppen weniger Aufgaben lösen. Als Vorteil zählen insgesamt mindestens zwei zusätzlich gelöste Aufgaben oder, bei exakt denselben gelösten Aufgaben, mindestens zwei eingesparte tatsächlich ausgeführte Aktionen. Unvollständige, widersprüchliche und falschen Familien zugeordnete Ergebnisse werden verworfen. Erfolg wird zusätzlich aus den Episodenstatus nachgezählt. Versiegelte Aufgaben und Trainingskarten sind keine Auswahlgrundlage.

Standardmäßig braucht ein Wechsel zwei Vergleiche mit nicht überlappenden Validierungsfamilien. Wiederholte Aufgaben liefern keine neue Bestätigung. Der Besitzer kann ein bis vier Bestätigungen einstellen. Bei gleichem Ergebnis bleibt die bisherige Strategie gewählt. Bei einem späteren wiederholt belegten Vorteil der anderen Strategie kann UGIN zurückwechseln.

Neue Algorithmen werden dadurch nicht erfunden. Die Verfahren und Auswahlregel sind von uns programmiert; die Entscheidung hängt von tatsächlich gemessenen Ergebnissen ab. Bestehende Quellcodeexperimente bleiben ein eigener Entwicklungsweg. Diese Funktion ist keine allgemeine autonome Forschung.

## Veränderung, Speicherung und Rücknahme

Manuelle Einstellungen bleiben als Ausgangswerte erhalten. Die Automatik speichert pro Weltart eine darüberliegende Wahl mit einem Fingerabdruck der Einstellungen und des Hauptmodell-/Datenstands. Bei geänderten Budgets, Weltgrößen, Ausgangsgewichten, Lehrdaten oder anderen Einstellungen gilt die alte Wahl nicht weiter. Der nächste passende Vergleich muss sie erneut begründen.

`Lernsteuerung` zeigt die letzte Auswahl, ausstehende Bestätigungen, kompakte Ergebnisse und die tatsächlich wirksame Strategie. `applicable=false` bedeutet, dass die alte Auswahl nicht mehr zum aktuellen Kontext passt. Größenanpassungen können ebenfalls eine erneute Bewertung erforderlich machen. Höchstens 16 Vergleichsentscheidungen bleiben im Steuerungsverlauf. Ausstehende Familien und Entscheidungen überstehen einen Neustart. `Weltlabor zurücksetzen` löscht auch diese Strategiewahlen und den Steuerungsverlauf.

Das Schaltlabor berücksichtigt nun auch `use_memory=false`: Die gespeicherten Bitregeln werden dann bei der Vorhersage nicht verwendet; die begrenzte neuronale Zustandsausgabe bleibt verfügbar. Abschalten löscht die Regeln nicht. Ein Laborreset kann sie entfernen.

## Schutzrahmen und Grenzen

Die Lernsteuerung darf ausschließlich zwischen den beiden unterstützten Suchverfahren wählen. Sie erweitert keine Werkzeug- oder Netzwerkberechtigung und verändert weder Kern noch SÜU, USD oder Selbstschutz. `strategy.py` gehört zu den veränderlichen Lernmodulen; alle Schutzdateien der v08-Prüfbasis bleiben bytegleich.

Die Vergleiche laufen nach Kandidatentraining und dessen versiegelter Auditphase, lesen aber keine versiegelten Ergebniswerte. Die Strategieentscheidung überträgt keine Gewichte ins Hauptmodell. Hierfür bleibt der gemeinsame Übernahmeprüfer für beide Weltarten und bisherige Textfähigkeiten erforderlich.

Kleine Validierungsgruppen können zu falschen Einschätzungen führen. Wiederholte Validierung ist keine formale Generalisierungsgarantie. Bei fehlendem Vorteil oder überschrittenem Vergleichsbudget erfolgt keine automatische Umstellung. Allgemeine Sprachkompetenz, selbständige Forschung, Übernahme ganzer Regelgedächtnisse ins Hauptsystem und die produktive OS-Installation bleiben offene Arbeiten.
