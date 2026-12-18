# Geprüfter Architekturwechsel in einen neuen Lernzweig

`ugin.architectureflow` verbindet einen ausgewählten Graphversuch mit einem
anschließend tatsächlich verwendbaren Lernplan. Der alte Plan wird nicht
umgeschrieben. Ein neuer Zweig erhält die geprüfte Graphkonfiguration und
deren Gewichte als Initialisierung; sein Steuerzustand bleibt zunächst
`stop`.

## Ablauf und Belege

1. `prepare` bindet einen bereits abgeschlossenen Eintrag aus dem
   `state.json` des bisherigen Lehrplans. Eltern-Bundle, Elternprüfbericht,
   Trainingsdaten, Graphgewichte, Suchentscheidung und unabhängige Auditdaten
   werden mit Prüfsummen in einem neuen Ablaufordner eingefroren.
2. Der Graph muss der abgeschlossene, über Validierung ausgewählte Versuch
   aus `graphlab search` sein. Die Daten müssen zur gewählten Elternrunde
   gehören. Dieser Weg behandelt frisch trainierte Graphen: Ihnen werden
   keine angeblich übernommenen Elterngewichte oder Trainingshistorien
   zugeschrieben.
3. `assess` erzeugt über einen festen Python-Unterprozess einen Checkpoint
   aus dem deklarativen Grapharchiv. Der Prozess trainiert dabei nicht.
   Anschließend prüft derselbe unabhängige Registry-Prüfweg den Kandidaten
   gegen das eingefrorene Eltern-Bundle. Das Audit muss neue Aufgabenfamilien
   gegenüber Elternmodell und Kandidat enthalten. Die belegten Fachbereiche
   des Elternprüfberichts müssen abgedeckt bleiben.
4. Nur ein bestandener Vergleich erhält die Phase `reviewed`. Eine
   gescheiterte Bewertung bleibt `rejected` und kann nicht als neuer
   Lernzweig angenommen werden.
5. `accept` ist die ausdrückliche Besitzeraktion. Sie erstellt einen neuen
   Lehrplan samt Konfiguration, Initialbundle und `architecture-origin.json`
   atomar, ohne vorhandene Verzeichnisse zu ersetzen. Danach kann der
   Besitzer diesen neuen Plan starten.

Der Referenzvergleich verwendet eine **separate Prüfregistry ohne aktives
Hauptmodell**. Sein Typ `reference_bundle` ist nicht über `Registry.activate`
aktivierbar. Eine angenommene Forschungsarchitektur ist deshalb noch keine
Freigabe als Hauptchatmodell. Für diese Übernahme bleibt der eigenständige
Hauptmodell-Prüf- und Freigabeweg erforderlich.

## Befehle

Im Projektordner mit der eingerichteten Trainingsumgebung:

```bash
python -m ugin.architectureflow prepare \
  --from-learning-home /pfad/bisheriger-lehrplan \
  --round-record /pfad/abgeschlossener-rundeneintrag.json \
  --graph-trial /pfad/architektursuche/trial-000 \
  --independent-audit /pfad/neues-audit.sqlite \
  --registry /pfad/separate-pruefregistry \
  --output /neuer/pfad/architekturwechsel

python -m ugin.architectureflow assess \
  --root /pfad/architekturwechsel --seconds 120 --memory-mib 4096 --limit 128

python -m ugin.architectureflow accept \
  --root /pfad/architekturwechsel \
  --destination /neuer/pfad/graph-lehrplan --rounds 8 --steps 100 --device cpu
```

`--round-record` enthält exakt einen bereits gespeicherten Eintrag aus
`state.json["rounds"]`. `--graph-trial` muss zur Auswahl in der benachbarten
`search-report.json` passen. Die Ausgabepfade müssen neu sein. Für den
Lehrplan ist ein Graphkontext von mindestens 192 Bytes erforderlich.

Der Generator startet nach `accept` kein Training. Ein späterer ausdrücklicher
Start verwendet den neuen Datenordner, beispielsweise:

```bash
UGIN_LEARNING_HOME=/pfad/graph-lehrplan ./train.sh start --max-seconds 3600
```

Der folgende Trainer verwendet dann das angenommene Graphmodell. Seine
eigene Optimiererhistorie beginnt neu; die Herkunft der übernommenen
Gewichte bleibt erhalten. Die Parameter `rounds`, `steps` und `device`
gelten für diesen neuen Zweig. Niveaugrenze und Strategiemodus werden aus
dem eingefrorenen Elternplan übernommen. Zusätzliche Forschungs- oder
Netzwerkfreigaben werden nicht übertragen oder neu erteilt.

## Wiederaufnahme und Grenzen

`flow.json` mit Prüfsumme beschreibt die unveränderlichen Eingaben;
`state.json` enthält die Phase und die Verweise auf Bewertungen.
Jeder Prüfversuch besitzt einen eigenen Ordner, sodass eine Unterbrechung
keinen früheren Versuch überschreibt. Eine bereits abgeschlossene
Bewertung wird beim nächsten `assess` wiedergegeben.

Falls der neue Lernzweig bereits atomar veröffentlicht wurde, aber die
abschließende Zustandsnotiz unterbrochen wurde, kann derselbe `accept`-Aufruf
den vorhandenen passenden Zweig erkennen und den Zustandsübergang
vervollständigen. Die Herkunft, Initialgewichte und Konfiguration werden
erneut geprüft. Ein fremdes oder verändertes Ziel wird nicht ersetzt.

Eltern-Bundles benötigen einen vollständigen Beleg der bisher gesehenen
Aufgabenfamilien. Ältere Bundles ohne diese Information müssen anhand der
tatsächlichen ursprünglichen Datensätze migriert werden. Der Ablauf
ergänzt fehlende Historie nicht durch Vermutungen.

Die Umsetzung verwendet den Linux-Prüf- und Lehrplanweg sowie die atomare
Veröffentlichung `renameat2(RENAME_NOREPLACE)`. Windows ist für diesen
Koordinationsweg nicht abgenommen. Kleine Tests mit synthetischen Aufgaben
belegen die technische Verbindung, keine allgemeine Überlegenheit einer
Architektur und keine Garantie auf spätere Superintelligenz.
