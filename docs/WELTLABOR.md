# Gemeinsames Weltlabor · 0.7.0

Das Labor verbindet die vier besprochenen Forschungsansätze in einem ausführbaren Trainingsprogramm. Es ist ein begrenztes Experimentierfeld für unseren eigenen NumPy-Transformer. Es beweist weder allgemeines Sprachverständnis noch einen Weg zur Superintelligenz.

## Was die Welten enthalten

Ein Generator baut reproduzierbare zusammenhängende Labyrinthe aus 3 × 3 bis 12 × 12 Zellen, mit Position, Ziel, Schlüssel und verschlossener Tür. Die Physik kennt sechs Aktionen: N/S/E/W gehen, T Schlüssel aufnehmen, O Tür öffnen. Die Einzelziele heißen Ziel erreichen, Schlüssel besitzen und Tür öffnen. Im Transfertest werden bislang nicht unterrichtete Kombinationen dieser Ziele verlangt. Es gibt keine Host-, Netzwerk- oder Geräteaktionen in diesen Welten.

Größere Karten enthalten mehr Zustände und meist längere Lösungswege. Die Schwierigkeit ist damit beeinflussbar, aber nicht für jede zufällige Karte streng monoton. Das Labor begrenzt außerdem Episodenlänge, Lehrwelten, Lernupdates, Varianten, Wiederholungen und Laufzeit. Das feste Modellkontextlimit von 256 Bytes kann große Einstellungen zusätzlich ablehnen; eine zulässige Generatorgröße garantiert nicht, dass jede Modellkonfiguration sie verarbeiten kann.

## Die vier verbundenen Ansätze

1. **Eigene Welten:** Eine Referenzphysik erzeugt die Beobachtungen und prüft tatsächlich ausgeführte Aktionen. Ein Suchverfahren erzeugt Lehrlösungen ausschließlich für Trainingskarten.
2. **Geerdete Mini-Sprache:** Derselbe Transformer lernt die nächste Aktion sowie Folgezustände aus Kartenbeschreibungen und kurzen Zielanweisungen. Beschreibungen sind kompakt kodiert, keine allgemeine deutsche Umgangssprache.
3. **Neue Karten und Kombinationen:** Vollständige Kartentopologien werden dauerhaft per Hash auf Training, Validierung und versiegelte Prüfung verteilt. Andere Ziele auf derselben Karte wechseln den Split nicht. Zielkonjunktionen bleiben dem direkten Weltunterricht vorenthalten. Die versiegelte Prüfung folgt erst nach Auswahl des Kandidaten und steuert weder Auswahl noch Größenautomatik.
4. **Architektur- und Planungsvergleich:** `policy` nutzt die neuronale Aktionsausgabe. `lookahead` vergleicht zwei vom Netz vorgeschlagene Aktionen anhand gelernter Folgezustände. `layer` trainiert eine zusätzliche Transformer-Schicht. Ab 0.6 ergänzt `planner` eine mehrschrittige Suche über gelernte Zustände. Alle erhalten dieselben Lehrwelten und Anfangsgewichte; Wiederholungen verändern die Stichprobenreihenfolge. Mit `from_zero:true` starten die Varianten stattdessen mit eigenen Zufallsgewichten je Wiederholung.

Die Vorausschau verwendet eine handgeschriebene Ziel-/Entfernungsheuristik und strukturierte Zielinformationen. Sie hat einen Schritt Horizont und ist kein vollständig erlerntes allgemeines Planungssystem. Bei der Auswahl werden weder der exakte Weltübergang noch die Suchlösung benutzt. Der Prüfer verwendet die Referenzphysik im selben Prozess; dies ist eine algorithmische Trennung, keine zusätzliche OS-Sicherheitsgrenze gegen manipulierten Modellcode.

## Bedienung

In der Desktopoberfläche gibt es Start-/Stoppknöpfe und einen Weltlaborstatus. Einstellungen erfolgen im Chat:

```text
Weltlabor einstellen: {"size":3,"min_size":3,"max_size":6,"auto":true,"cycles":3,"updates":20,"repeats":1}
Weltlabor starten
Weltlabor
Weltlabor stoppen
```

Für eine einzelne manuelle Episode:

```text
Welt neu
Weltaktion: N
Weltaktion: T
Weltaktion: O
Weltaktion: UGIN
```

`UGIN` lässt den gespeicherten Laborkandidaten einen Schritt wählen; ohne Kandidat wird das aktive Modell benutzt. Die kompakte Beobachtung enthält `n` Größe, Hex-Kartenverbindungen (N=1, S=2, E=4, W=8), `p` Position, `z` Ziel, `k` Schlüssel, `d` Türenden, `i` Schlüsselbesitz und `o` Türstatus. Positionen werden zeilenweise ab null gezählt. Das Verfahren besitzt noch keine grafische 3D-Welt.

Alternativ im Projektordner, bei gestopptem anderen UGIN-Prozess für denselben Datenordner:

```bash
.venv/bin/python -m ugin worldlab --state /ABSOLUTER/PFAD/zum/laborzustand --world-config config/worldlab-example.json
```

## Einstellbare Grenzen

| Einstellung | Bedeutung / Grenzen |
|---|---|
| `size`, `min_size`, `max_size` | Seitenlänge und erlaubter Automatikbereich; 3–12 |
| `auto` | Standard false; leistungsabhängige Größenanpassung |
| `train_worlds` | 2–32 Lehrkarten je Runde |
| `test_worlds` | 2–12 Karten je Prüfgruppe |
| `max_steps` | 4–512 Aktionen je Episode |
| `updates` | 1–200 Gradientenupdates je Kandidat |
| `repeats` | 1–3 Trainingswiederholungen |
| `cycles` | 1–10 aufeinanderfolgende Runden |
| `seconds` | 5–60 Sekunden je Variante einschließlich Vor-/Nachprüfungen; zusätzliche begrenzte Endprüfung |
| `variants` | Liste aus policy, lookahead, planner, adaptive, layer |
| `from_zero` | Standard false; für neue Zufallsinitialisierungen true |

Zeitbudgets können zu unvollständigen Läufen führen. Solche Kandidaten werden nicht ausgewählt. Temperaturpause und Stopp bleiben aktiv; eine Temperaturpause kann die verstrichene Gesamtzeit verlängern. Größere Welten benötigen passende Schritt- und Zeitbudgets. Generation hat ebenfalls ein festes Suchbudget und kann unmögliche Einstellungen ablehnen.

Bei `auto:true` betrachtet der Regler nur vollständige Validierungen gleicher Größe und Schrittgrenze. Mindestens zwei Läufe und acht Prüfepisoden sind nötig. Ab 80 % Erfolg steigt die Größe um eins, bei höchstens 20 % sinkt sie um eins, innerhalb deiner Grenzen. Bei drei Prüfwelten pro Runde sind dafür mindestens drei Runden nötig. Das ist eine einfache, nachvollziehbare Heuristik, kein Beweis autonomen wissenschaftlichen Denkens. Du kannst nach einem Stopp Größe und Grenzen jederzeit ändern.

## Fortsetzung und Protokolle

Der beste vollständig geprüfte Versuch wird als **Laborkandidat** gespeichert, auch wenn sein Erfolg null beträgt. „Ausgewählt“ bedeutet daher nicht „verbessert“. Folgerunden trainieren darauf weiter und wiederholen zuvor erzeugte Lehrdaten. Neue Weltlehrdaten bleiben neben den vorhandenen Lehrfächern im gemeinsamen Modellkorpus. Maximal 20.000 Beispiele und 24 MiB Korpus sind vorgesehen.

Im Datenordner unter `worldlab/` liegen Modell und Korpus mit SHA-256-Prüfung, aktueller und vorheriger Zeiger, `report.json` und bis zu 20 Rundendateien unter `reports/`. Berichte enthalten Seed, Budgets, Architektur, reale Updates, Laufzeit, Vorher-/Nachher-Erfolg, Vorhersagegenauigkeit und getrennte Prüfgruppen. Nach Neustart wird der Kandidat wieder geladen. Änderungen am aktiven Modell oder seinen freigegebenen Daten sperren die Fortsetzung des alten Kandidaten; dann `Weltlabor zurücksetzen` verwenden. Zurücksetzen archiviert den Zeiger und ist keine vollständige Datenlöschung aus Backups.

Labortraining ersetzt das aktive Chatmodell nicht. Ab 0.6 gibt es einen gesonderten, explizit gestarteten Prüfweg für Gewichte gleicher Struktur: [Ausbau 0.6](AUSBAU-06.md). Er prüft frische Welten und Erhalt bisheriger Fächer; eine universelle Leistungs- oder Vergessensgarantie besteht nicht. Dauerhafte Strukturfreigaben und die Sicherheitsdienste bleiben in ihrem bisherigen Umfang bestehen. Neue Daten- oder Kontaktfreigaben ergeben sich daraus nicht.

## Gemessener Stand

Im mitgelieferten Integrationstest laufen echte neuronale Vorwärtsrechnungen, zwei Gradientenupdates je Variante, getrennte Weltprüfungen und Wiederaufnahme nach Neustart. Alle drei Varianten waren vollständig ausführbar. Keine löste eine Validierungs- oder Transferwelt; auch die zwei versiegelten Endprüfungen scheiterten. Der ausgelieferte ursprüngliche Modellstand wurde nicht verändert. Für die Tests wird ausschließlich in einem temporären Test-Backend ein 45-°C-Sensor simuliert.

Weitere Lernschritte können Leistungen verbessern, müssen es aber nicht. Mehr Weltarten, Gedächtnis über lange Episoden, längere erlernte Planung, echte Sprachkompetenz und belastbare allgemeine Selbstverbesserung benötigen zusätzliche Entwicklung und Forschung. Die vier Ansätze sind jetzt technisch verbunden; ihre erhoffte langfristige Leistungsfähigkeit ist weiterhin offen.


## Ergänzung 0.6

Episodisches Gedächtnis, nachgerechnetes Trainingsreplay, Planungsbudgets, Vorschau-Modus und getrennte Übernahmeprüfung werden in [AUSBAU-06.md](AUSBAU-06.md) erläutert. Aussagen dieses ursprünglichen Laborberichts über den kurzen Null-Erfolgs-Test beziehen sich auf 0.5.


Ab 0.7 ergänzt `adaptive` gelernte lokale Erfahrungsregeln, schemabeschränkte Zustandsausgabe und Teilfolgen. Konfiguration, Speicherformate und Messgrenzen: [DYNAMIK.md](DYNAMIK.md).
