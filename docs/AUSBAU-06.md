# Ausbau 0.6 · gemeinsamer Lern- und Prüfweg

Der Auftrag bleibt die gesamte UGIN-Vision: Sprache/Programmieren, vielseitige Lernwelten und Selbstschutz. Diese Version schließt drei konkrete Softwarelücken. Die übrigen Forschungsziele sind nicht dadurch bereits gelöst.

## Mehrschrittiges Planen

Die zusätzliche Variante `planner` durchsucht vorhergesagte Handlungsfolgen mit begrenzter Tiefe und Breite. Sie benutzt ausschließlich Folgezustände, die der vorhandene Transformer erzeugt. Nach jeder real ausgeführten Aktion wird mit der neuen Beobachtung erneut geplant. Zyklusvermeidung und Besuchszähler verringern stumpfe Wiederholungen innerhalb einer Episode. Ziel-/Entfernungsbewertung und Suchalgorithmus sind handgeschriebene Hilfen. Das ist keine vollständig erlernte allgemeine Denkfähigkeit.

`plan_depth` erlaubt 1–8 Schritte, `plan_width` 1–4 Strahlen und `plan_nodes` 1–128 Zustandvorhersagen pro Entscheidung. Ungültige Vorhersagen werden verworfen. Das Schema begrenzt Werte, garantiert aber keine richtige Vorhersage. Bei fehlendem gültigem Plan greift eine ausdrücklich gekennzeichnete einfache Explorationsregel. Je tiefer die Planung, desto mehr Modellrechnungen werden benötigt; Zeitlimits können einen Versuch als unvollständig beenden.

```text
Weltlabor einstellen: {"variants":["planner"],"plan_depth":3,"plan_width":2,"plan_nodes":24,"seconds":60}
Weltlabor starten
Weltlabor
```

`preview_mode` kann policy, lookahead oder planner sein und bestimmt die manuellen Schritte mit `Weltaktion: UGIN`. Die bisherigen drei Standardvarianten bleiben als günstigerer Vergleich erhalten. `config/worldlab-planner.json` ist ein ausführbares Beispiel.

## Episodisches Gedächtnis und Lernen aus Fehlern

Bis zu 128 abgeschlossene Episoden mit höchstens 512 Übergängen je Episode werden lokal in `memory.sqlite`, Tabelle `world_episodes`, gespeichert. Jede enthält Karte, Familie, Datensplit, tatsächlich ausgeführte Aktionen, tatsächliche Folgezustände, Modellfingerabdruck und Ergebnis. Abgebrochene Episoden zählen nicht als vollständige Erfolge. Interaktive Besitzer-Episoden sind als solche gekennzeichnet und gelten nicht als neuronaler Leistungsnachweis.

Auch ein gescheiterter Versuch enthält richtige Lehrsignale: Die tatsächlich beobachteten Folgezustände. Vor Replay werden Karte, Split und Übergänge erneut mit der Referenzphysik geprüft. Ausschließlich Trainingswelten mit Einzelzielen liefern solche Beispiele; Prüfwelten und zurückgehaltene Zielkonjunktionen werden ausgeschlossen. Pro Runde werden höchstens 512 solcher Replaybeispiele ergänzt. Die vorhandenen Batchregeln halten Weltbeispiele und Wiederholung anderer Lehrdaten getrennt.

Die Aktionswahl kann keine alten Prüfungslösungen aus der Datenbank abrufen. Sie erhält nur die aktuelle Beobachtung und Besuchszähler ihrer laufenden Episode. Ein allgemeines autobiografisches Bewusstsein oder universelles Langzeitgedächtnis wird damit nicht behauptet.

```text
Weltgedächtnis
```

## Geprüfte Verbindung zum Hauptmodell

```text
Weltlabor übernehmen
```

Dieser Befehl oder der entsprechende Desktopknopf startet eine Hintergrundprüfung mit höchstens 180 Sekunden kooperativem Arbeitsbudget, zuzüglich möglicher Temperaturpause. Er setzt nicht ungeprüft das Labormodell ein.

1. Freigabepolicy, Wiederherstellungssperre und Fingerabdruck des Ausgangsmodells und aller Hauptdatensplits müssen stimmen.
2. Architektur, Adapter und Fachzuordnungen müssen exakt dieselben wie im Hauptmodell sein. Zusätzliche Labor-Schichten oder anderer Kontext werden über diesen Weg abgelehnt. Strukturänderungen behalten den vorhandenen USD-Weg.
3. Beide Modelle werden auf dem unveränderten bisherigen Hauptkorpus verglichen, einschließlich separater Fächer, fester Anker und frei erzeugter Validierungsantworten.
4. Frisch gezogene Validierungswelten prüfen Einzelziele und Kombinationen. Beide Modelle verwenden dieselbe reine neuronale Politik; die Planungsheuristik darf keinen bloßen Gewichtsfortschritt vortäuschen. Es müssen insgesamt mindestens zwei zusätzliche Welten gelöst werden, ohne Rückgang in einer der beiden Prüfgruppen.
5. Bei Textvorhersagen sind höchstens +1 % +0,005 Gesamtverlust, +3 % +0,01 je Fach/Anker und -0,005 Bytegenauigkeit zulässig. Die exakte Antwortquote darf nicht sinken. Das sind Stichprobengrenzen, keine Garantie vollständiger Vergessensfreiheit.
6. Unmittelbar vor dem Schreiben werden Quelle und Stoppstatus nochmals geprüft. Erst dann wird ein dauerhafter Hauptcheckpoint geschrieben und der aktive Modellstand ausgetauscht. Der vorherige Hauptcheckpoint bleibt erhalten.

Versiegelte Endprüfungen steuern diese Entscheidung nicht. Labortextdaten werden nicht still in den freigegebenen Hauptkorpus importiert; übertragen werden Gewichte, nicht neue externe Lehrdaten oder Rechte. Die bestehenden Korpus-/Widerrufswege bleiben erhalten. Der bisherige Laborkandidat wird nach erfolgreicher Übernahme archiviert; weitere Laborrunden starten beim neuen Hauptmodell. Alte Backups sind dadurch nicht gelöscht. Eine gute Entscheidung für zukünftige normale Trainingsläufe ist damit nicht garantiert; deren bestehende Prüfungen überwachen weiterhin primär Textkompetenz.

`worldlab/transfer-report.json` enthält beide Textmessungen und Weltprüfgruppen, Ablehnungsgründe und Übernahmestatus. `Weltlabor` zeigt die Zusammenfassung an. Ein abgelehnter Kandidat bleibt eine verwertbare Forschungsaufzeichnung, kein erfolgreicher Fortschritt.

## Was als Nächstes wirklich noch fehlt

| Bereich | Vorhanden | Weiter offen / Abnahmekriterium |
|---|---|---|
| Sprache und Programmieren | Eigener Transformer, geprüfte Lehrdatenwege, Code-Sandbox, Fehlerakte | Zuverlässige freie Antworten und eigenständig funktionierende Programme auf neuen unabhängigen Aufgaben; Modellkapazität und Datenqualität müssen erforscht werden |
| Weitere Welten und Planung | Variable Labyrinthe, Schlüssel/Tür, Zielkombinationen, begrenzte gelernte Suche | Weitere unabhängige Physiken, teilweise beobachtbare Welten, längere Aufgaben und nachgewiesener Transfer |
| Selbstschutz | Separater USD/SÜU, Quarantäne, Integritätsprüfung, synthetischer Schutzsensor | Zielgeräteinstallation, echte Angriffserkennung und Dateianalyse; derzeit kein PC-weites Antivirus/IDS |
| Selbstentwicklung | Geprüfte begrenzte Strukturkandidaten und ausgewählte Codeexperimente | Zuverlässige eigene Forschungsentscheidungen und sichere allgemeine Weiterentwicklung sind unbewiesen |

Das bleibt ein Entwicklungs- und Forschungsprojekt. Es gibt keinen seriösen Nachweis, dass der aktuelle Grundstein allein durch hinreichend langes Training alle diese Fähigkeiten oder Superintelligenz entwickelt. Weitere Software, Daten, Rechenressourcen und unabhängige Kompetenzprüfungen bleiben notwendig. Es wurden keine fremden Modellgewichte eingebaut.
