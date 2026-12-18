# Ausbau 0.9: mehrere Weltarten erhalten, Umwege planen, Schwierigkeit anpassen

UGIN wird hier als ausführbare Forschungsplattform weiterentwickelt. Dieses Release erweitert konkrete Mechanismen; es liefert keine Garantie, dass durch Trainingsdauer allgemeine oder übermenschliche Intelligenz entsteht.

## Suchfront statt ausschließlich schichtweisem Abschneiden

```text
Weltlabor einstellen: {"plan_strategy":"frontier","plan_depth":5,"plan_width":4,"plan_nodes":32}
```

`beam` bleibt die bisherige Standardstrategie. `frontier` hält eine offene Prioritätswarteschlange möglicher Wege. Ein zunächst ungünstiger Umweg kann später untersucht werden, statt nach einer Tiefenstufe endgültig wegzufallen. Günstigere Wege zum selben vorhergesagten Zustand verdrängen längere, zyklische Wege entfallen. Für Labyrinth und Schaltwelt wird das Ziel am vorhergesagten Zustand erkannt; danach wird nur die erste primitive Aktion tatsächlich ausgeführt. Die neue Beobachtung bestimmt die nächste Planung.

Die Suche arbeitet über gelernte Zustandsvorhersagen, nicht über die Referenzphysik. In der Schaltwelt liefert derselbe eigene Transformer die Aktionsrangfolge, während aus Trainingsversuchen gelernte Bitregeln die Übergänge vorhersagen können. Zielmerkmale, Zustandsdarstellung, Suche und Bewertungsheuristik sind von uns programmiert. Dies ist keine selbst erfundene allgemeine Denkfähigkeit.

Die bestehenden Grenzen gelten weiter: Tiefe 1–8, Verzweigungsbreite 1–4 und maximal 128 Übergangsvorhersagen je Planung. Auch verworfene Vorhersagen und einzelne Schritte einer Teilfähigkeit zählen. Die offene Suche erweitert keine Modell-, Datei- oder Netzwerkrechte. Sie ist nicht vollständig: Verzweigungsbegrenzung, Tiefenlimit und fehlerhafte Weltmodelle können weiterhin Lösungen verhindern.

## Gemeinsame Übernahmeprüfung

```text
Weltlabor übernehmen
```

Ein Kandidat wird jetzt anhand beider Weltarten geprüft, auch wenn sein letzter Trainingslauf nur eine davon betraf. Jede Art bekommt zwei frische Validierungsgruppen; die zweite Schaltgruppe benutzt soweit möglich ein weiteres Bit. Versiegelte Aufgaben bleiben aus der Übernahmeentscheidung ausgeschlossen.

Alle vier Gruppen müssen vollständig sein. Keine einzelne Gruppe darf weniger Aufgaben lösen als das bisherige Hauptmodell; insgesamt müssen mindestens zwei zusätzliche Aufgaben gelöst werden. Dazu kommen unverändert die Fach-, Antwort- und Vergessensprüfungen. Fehlende Gruppen, ungültige Zähler, Abbruch, geänderte Ausgangsdaten, widerrufene Übernahmepolicy oder Wiederherstellungssperre verhindern die Übernahme.

Beide Modelle werden hier ausschließlich anhand ihrer Aktionsgewichte geprüft. Planer, Schaltregeln, Erinnerungsabruf und Referenzlehrer liefern keine Antworten. Dadurch kann ein besserer handprogrammierter Suchalgorithmus keinen neuronalen Lernfortschritt vortäuschen. Die Laborregeln bleiben im Labor; der Prüfweg überträgt Gewichte gleicher Struktur, keine neuen Lehrdaten oder Berechtigungen. Ein Ausbau, der gelernte Regelgedächtnisse als Bestandteil eines produktiven Gesamtagenten übernimmt, bleibt getrennte Arbeit.

Das JSON-Übernahmeprotokoll hat Schema 2 mit `worlds_before`/`worlds_after` für `maze` und `switch`. Die alten Labyrinthfelder bleiben zur Lesbarkeit erhalten. Abgleich von Modell-/Datenstand, Stopp und Policy erfolgt erneut direkt vor dem Speichern.

## Automatisches Schaltcurriculum

```text
Weltlabor einstellen: {"auto":true,"cycles":2,"switch_bits":4,"switch_min_bits":3,"switch_max_bits":5,"test_worlds":4,"plan_strategy":"frontier"}
Schaltlabor starten
Schaltlabor
Weltlabor stoppen
```

Das Schaltlabor unterstützt die eingestellte Zahl von Trainingszyklen. Nach jedem vollständigen Lauf speichert es ein begrenztes Validierungsprotokoll. Erst mindestens zwei vergleichbare Läufe und acht Prüfaufgaben können eine Anpassung auslösen. Bei mindestens 80 Prozent Erfolg steigt die Größe um ein Bit, bei höchstens 20 Prozent sinkt sie um eins. Sonst bleibt sie gleich. Betrachtet werden höchstens die letzten vier passenden Läufe; insgesamt bleiben höchstens 32 Einträge erhalten.

Vergleichbar bedeutet gleiche aktuelle Bitgröße, Schrittlänge und Suchbudgets einschließlich Strategie. Unvollständige oder ungültige Einträge zählen nicht. Versiegelte Erfolge werden nicht zur Anpassung gelesen. Besitzergrenzen zwischen drei und acht Bits gelten auch bei automatischer Anpassung. Größe, Protokoll, Kandidat und gelernte Regeln überstehen einen Neustart. Ein Abbruch oder unvollständiger Lauf stoppt die Zyklusfolge. Temperatur-, Zeit-, Korpus- und sonstige Trainingsbudgets gelten weiter.

Die Schwellen sind von uns vorgegebene Curriculumregeln, keine vom Modell erfundene Forschungspolitik. Kleine Prüfgruppen bleiben statistisch unsicher. Frühere Validierungsfamilien können bei weiteren Läufen wieder erscheinen; sie werden dadurch nicht zu Trainingsbeschriftungen.

## Schutzrahmen

Kern, Policy und alle in `tests/protected-v08.json` festgehaltenen Schutzmodule sind gegenüber 0.8 bytegleich. Diese Entwicklung verändert nur freigegebene Lern-/Planungsmodule, Oberfläche/Versionspfade, Tests und Dokumentation. Neue Such- und Trainingsfunktionen führen ausschließlich lokale Simulationsaktionen aus.

Die lokale Demo unter derselben UID ist keine OS-Sicherheitsgrenze. Die produktive Installation mit getrennten Dienstkonten auf dem Zielgerät bleibt offen. Neue Prüfungen und tatsächliche Ergebnisse stehen in [ABNAHME.md](ABNAHME.md).
