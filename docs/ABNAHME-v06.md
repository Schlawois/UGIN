# Prüfumfang und offene Anforderungen · 0.6.0

Stand: 18.10.2026. Diese Version ergänzt mehrschrittige Planung, nachrechenbare Episoden und einen geprüften Gewichtstransfer. Die gesamte langfristige UGIN-Vision ist weiterhin nicht erfüllt. Zuverlässige allgemeine Sprache, allgemeine Projektplanung, vielseitige reale Handlungsmöglichkeiten und PC-weiter lernender Selbstschutz sind keine erreichten Eigenschaften.

## Was implementiert ist

- Mehrschrittige Suche über gelernte Folgezustände, mit Tiefe 1–8, Breite 1–4 und höchstens 128 Vorhersagen je Entscheidung. Heuristische Zielbewertung, Zyklusvermeidung und begrenzte Exploration sind ausdrücklich Teil des Verfahrens.
- Persistente Akte mit maximal 128 vollständigen Episoden. Replay verwendet ausschließlich erneut nachgerechnete Übergänge aus Trainingswelten mit Einzelzielen. Validierung, versiegelte Karten und zurückgehaltene Zielkombinationen liefern keine Replay-Lehrdaten. Bei der Aktionswahl werden alte Prüfungslösungen nicht abgerufen.
- Getrennt gestartete Übernahmeprüfung für Gewichte mit identischer Modellstruktur. Frische Weltprüfungen müssen mindestens zwei zusätzliche Erfolge ohne Rückgang in einer Prüfgruppe zeigen. Textfächer, Anker und freie Antworten müssen die Erhaltungsgrenzen bestehen. Quelle, Policy und Stoppstatus werden unmittelbar vor dem Checkpoint nochmals geprüft. Strukturänderungen behalten ihren bisherigen USD-Weg.
- Gemeinsame Startsperre gegen paralleles normales und Labortraining sowie Aktualisierung freigegebener Daten während eines Laborlaufs.

Bedienung, Schwellen und Grenzen: [AUSBAU-06.md](AUSBAU-06.md).

## Echte Modellmessung

Ein temporärer Kandidat erhielt zwei tatsächliche Gradientenupdates und wurde mit der mehrschrittigen Variante geprüft. Er löste eine von zwei einfachen Validierungswelten sowohl **vor als auch nach** dem Training. Keine der zwei Kombinationswelten oder zwei versiegelten Welten wurde gelöst. Die Genauigkeit seiner gelesenen Folgezustandsvorhersagen war null. Der einfache Erfolg kann deshalb nicht als erlernter mehrschrittiger Planungserfolg interpretiert werden; die Explorationsregel ist Teil des Systems.

Bei der gesonderten Gewichtstransferprüfung lösten weder Ausgangsmodell noch Kandidat eine der vier frisch gezogenen Welten mit reiner neuronaler Politik. Die Antwort-Bytegenauigkeit sank von 46,01 % auf 45,10 %, die freie exakte Antwortquote blieb bei 1/6. Auch ein Fachverlust überschritt die Erhaltungsgrenze. Die Übernahme wurde abgelehnt und das Hauptmodell blieb unverändert. Elf Episoden wurden gespeichert: eine Trainings-, acht Validierungs- und zwei versiegelte Episoden. Sieben überprüfte Trainingsübergänge konnten als Replay geladen werden.

Ein weiterer echter Laborlauf prüfte die bisherigen drei Varianten, ihre Gradientenupdates, Checkpoints und Wiederaufnahme. Die Rohberichte enthalten Seeds und Ergebnisse; diese kleinen Stichproben belegen keine allgemeine Kompetenzsteigerung.

## Automatisierte Abnahme

191 verschiedene Tests decken die bisherigen Funktionen und neue Planung, Budgets, verzögerte Zielerreichung in kontrollierten Testgraphen, Zyklus-/Wiederholungsvermeidung, Stopp, Speichergrenzen, Reparaturablehnung beschädigter Erfahrungen, Datensplits, Replay, Vergessensgrenzen, Übernahme/Ablehnung, Source-/Policyänderung und konkurrierende Startanfragen ab. Prüfungen einer erfolgreichen Übernahme verwenden ausdrücklich Testdoubles für Leistungswerte und prüfen den Commitmechanismus. Sie sind kein Beleg für eine tatsächlich lernbedingt erfolgreiche Modellübernahme. Der reale Kandidat wurde abgelehnt.

Echte Prozessintegration prüft weiterhin Unix-IPC, Datenfreigabe, Einmalcodes, OS-Sandbox, temporäre Installation, Fachadaptertraining und Unabhängigkeit der Sicherheitsdienste. Der Tk-/Xvfb-Test prüft die neue Oberfläche samt Chat und Zwischenablage. Prozess-, Trainings- und GUI-Tests laufen im Entwicklungsmodus mit derselben UID; der Trainingssensor wird nur im Test-Backend ausdrücklich auf 45 °C simuliert. Es wurde keine Rootinstallation auf dem Zielgerät durchgeführt.

Ruff E4/E7/E9/F/I, mypy mit check-untyped-defs und Shellsyntax werden geprüft. Rohdaten unter `docs/reports/v06/`. Statische Prüfungen und begrenzte Funktionstests sind keine Sicherheitszertifizierung.

## Unveränderter Liefermodellstand und offene Arbeiten

Die ausgelieferten eigenen Gewichte bleiben bei 600 übernommenen Updates und 33.571 Parametern. Labortests verändern ausschließlich temporäre Kopien. Der historische Seed löste 2/12 frei erzeugte Prüfantworten und ist keine zuverlässige allgemeine Sprach-KI.

Weitere Weltarten, teilweise beobachtbare Aufgaben, umfangreiche geeignete Lehrdaten, belastbare Sprach-/Programmierkompetenz und allgemeine autonome Forschung benötigen weitere Entwicklung und Nachweise. Ein systemweiter lernender Malware-/Angriffsschutz fehlt. Der bestehende Schutzsensor bleibt ein synthetisches Experiment; USD/SÜU und Quarantäne sind kein vollständiges Antivirus/IDS. Zielgerätekonten, Rechte, Sensoren und Wiederherstellung müssen auf der tatsächlichen Installation abgenommen werden.

Die bisherige detaillierte Abnahme bleibt in [ABNAHME-v05.md](ABNAHME-v05.md) erhalten. Mehr Trainingszeit allein garantiert weder diese fehlenden Fähigkeiten noch Superintelligenz.
