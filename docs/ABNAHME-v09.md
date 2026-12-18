# Prüfstand 0.9.0

## Neue ausführbare Funktionen

Optionale offene Suchfront über gelernte Zustände, gemeinsamer Gewichtstransferprüfer für Labyrinth und Schaltwelt sowie mehrere Schalttrainingszyklen mit validierungsbasierter Größenanpassung. [Bedienung und Mechanik](AUSBAU-09.md). Die bisherigen Lern-, Gedächtnis-, Download- und Schutzfunktionen bleiben erhalten.

## Suchvergleich mit gleichen Gewichten und Budgets

Der reale, selbst trainierte Byte-Transformer lieferte bei beiden Strategien die Aktionsrangfolge. Vier trainierende Schaltwelten beschrifteten dieselbe kleine Bit-Übergangstabelle. Beide Varianten erhielten identische Modellgewichte, Regeln, Prüfwelten und Grenzen: Tiefe 5, Breite 4, höchstens 32 Zustandsvorhersagen je Planung und acht tatsächliche Schritte je Episode.

| Unabhängig vom Training getrennte Prüfgruppe | Bisherige Suche | Offene Suchfront |
|---|---:|---:|
| Acht neue Vier-Bit-Welten | 8/8 | 8/8 |
| Acht neue Fünf-Bit-Welten | 7/8 | 8/8 |
| Acht versiegelte Fünf-Bit-Welten | 8/8 | 8/8 |
| Gesamt | 23/24 | 24/24 |

Das ist ein kleiner Vorteil der programmierten Suchstrategie in dieser festen Stichprobe, keine neue allgemeine neuronale Kompetenz. In diesem Vergleich fanden keine zusätzlichen Gradientenupdates statt. Zustandsdarstellung, Zielheuristik und Suchverfahren sind von uns vorgegeben; die Bitregeln stammen ausschließlich aus Trainingsproben. Beide Strategien bleiben wählbar, die bisherige bleibt Standard. Die versiegelten Ergebnisse steuern weder Training noch Curriculum oder Übernahme. [Vollständiger Bericht](reports/v09/frontier-e2e.json).

## Echter fortlaufender Trainingsversuch

Ein temporärer Kandidat durchlief zwei Schaltlaborzyklen mit jeweils einem tatsächlichen Gradientenupdate. Beide vollständigen Validierungen lösten 4/4 Aufgaben. Danach erhöhte das Curriculum die nächste Schwierigkeit von vier auf fünf Bits innerhalb der Besitzergrenzen drei bis fünf. Kandidat, Regeln, Verlauf und neue Größe wurden nach einem Neustart geprüft. Das Hauptmodell und der Liefermodellstand blieben unverändert. Ausschließlich im Test war der Temperatursensor auf 45 °C gesetzt. [Trainings-/Neustartbericht](reports/v09/curriculum-e2e.json).

## Echter gemeinsamer Übernahmeversuch

Nach zwei neuronalen Trainingsupdates im Labyrinth prüfte der neue Übernahmeweg Text/Fächer und vier frische Weltgruppen ohne Planer, Lehrer oder Regelgedächtnis. Vorher wie nachher wurden in jeder Weltgruppe 0/2 Aufgaben gelöst. Auch die Erhaltungsprüfung scheiterte. Der Kandidat wurde abgelehnt, das Hauptmodell blieb unverändert. Das belegt die Funktionsfähigkeit des Prüfwegs und weiterhin unzureichende eigene Modellleistung. Erfolgreiches Speichern bei erfüllten Kriterien ist zusätzlich mit ausdrücklich simulierten Messwerten getestet, kein realer Kompetenznachweis. [Übernahmeprotokoll](reports/v09/transfer-e2e.json).

## Weitere Verifikation

**235 automatisierte Tests bestehen ohne übersprungene Tests.** [Vollständiges Protokoll](reports/v09/all-tests-final.log). Ein zeitabhängiger Ratelimittest erhielt eine feste Testuhr, damit ein Minutenwechsel zwischen seinen Aufrufen keine zufällige Fehlermeldung erzeugt; die USD-Implementierung blieb unverändert.


Die Tests prüfen unter anderem einen Umweg, den die bisherige schichtweise Suche verwirft, Vorhersage-/Tiefenbudgets, Makroschritte, Zyklen und Abbruch. Übernahmeprüfungen verweigern fehlende, unvollständige und ungültige Gruppen sowie verschleierte Rückschritte einer Weltart. Die reine Schaltgewichtsprüfung nutzt nachweislich keine Lehrer-, Planungs- oder Weltmodellfunktion. Curriculumtests prüfen wiederholte Mindeststütze, Besitzergrenzen, unterschiedliche Suchbudgets, unvollständige Verläufe und Nichtverwendung versiegelter Ergebnisse.

Ein echter Brainprozess bestätigte Laborsteuerung, Ablehnung parallelen Trainings und Fortsetzung nach Neustart über Unix-IPC. Der Tk-/Xvfb-Desktop wurde gerendert und visuell geprüft. Diese Tests verwenden die Entwicklungsidentität; sie sind keine produktive Abnahme getrennter OS-Konten.

Ruff E4/E7/E9/F/I, mypy mit check-untyped-defs, Python-3.10-Syntax und Shellsyntax wurden geprüft. Alle in der v08-Basis geschützten Dateien einschließlich Kern und Policy sowie der ursprüngliche Liefermodellhash sind unverändert. [Statische Einordnung](reports/v09/STATIC-REVIEW.md) · [Hashprüfung](reports/v09/model-unchanged.json).

Das frisch entpackte 0.9-Paket wurde lokal installiert. Der neue Such-/Curriculumregler ließ sich über den Chat konfigurieren; Dateitriage und sämtliche Archiv-Prüfsummen wurden geprüft.

## Verbleibende Grenzen

Allgemeine Sprache und selbständige Forschung sind weiterhin schwach beziehungsweise nicht umgesetzt. Bessere programmierte Suche ersetzt kein allgemein verständiges Modell. Das Curriculum folgt von uns festgelegten Regeln. Die produktive Übernahme umfasst Gewichte gleicher Struktur; gelernte Labor-Regelgedächtnisse werden noch nicht als Teil eines aktiven Gesamtagenten übernommen. Die Dateitriage ist kein vollständiger Malware-Schutz. Eine sichere Dienstkontentrennung wurde auf dem Zielgerät weiterhin nicht installiert.

Aus „lange genug trainieren“ folgt keine zugesicherte Superintelligenz oder perfekte Starterkiste. Frühere Ergebnisse bleiben in [Abnahme 0.8](ABNAHME-v08.md) erhalten.
