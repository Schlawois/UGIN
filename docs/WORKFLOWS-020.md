# Lernabläufe konfigurieren, ansehen und gezielt fortsetzen

Die Workflows verbinden abgeschlossene Lernrunden mit Forschungsdatensätzen,
Codeprüfungen, Architekturvergleichen und freigegebenen Workeraufträgen.
Ein Profil legt beim Erstellen eines **neuen** Lernplans fest, welche dieser
Wege verwendet werden. Ein Profil ist keine USD-Freigabe: konkrete Anträge
benötigen weiterhin die Entscheidung im unabhängigen USD-Dialog.

Die folgenden Befehle werden im Projektordner mit eingerichteter
Trainingsumgebung ausgeführt. `UGIN_TRAINING_PYTHON` oder `.training-python`
bestimmt den Python-Interpreter; `UGIN_LEARNING_HOME` bestimmt den Lernordner.
Ohne diese Variable gilt `UGINDATA/learning` im Projekt. Die Beispiele verwenden
absichtlich Platzhalterpfade; diese müssen durch vorhandene eigene Dateien
ersetzt werden. `./train.sh --help` benötigt noch keine Trainingsumgebung.

## Ein unveränderliches Profil vorbereiten

Ein vollständiges Profil enthält genau diese sechs Felder:

```json
{
  "schema": 1,
  "usd_socket": null,
  "research_learning": false,
  "code": null,
  "architecture": null,
  "distributed": null
}
```

Dieses Beispiel schaltet alle zusätzlichen Wege aus. Speichere die Datei etwa
als `/eigener/pfad/workflow.json`. Für gewünschte Wege ersetze die jeweiligen
Werte anhand der folgenden Tabelle. Verwende absolute Eingabepfade, damit
Aufrufe aus verschiedenen Arbeitsverzeichnissen dieselben Dateien finden.

| Feld | Konfiguration | Bedeutung und Voraussetzungen |
| --- | --- | --- |
| `usd_socket` | `"/eigener/pfad/usd.sock"` | Bereits eingerichteter unabhängiger lokaler USD-Endpunkt. Für Forschungstraining, Code und Worker erforderlich; das Profil startet keinen USD. |
| `research_learning` | `true` | Bereitet geeignete Forschungsergebnisse als Datensatzanträge vor. Nur unabhängig geprüfte und von USD freigegebene Zeilen gelangen über den bestehenden Abruf in spätere Runden. |
| `code` | Objekt wie unten | Vergleicht geeigneten Forschungscode mit der festgelegten Basis; optional erzeugt die begrenzte Codesuche zusätzliche Vorschläge. |
| `architecture` | `{ "audit": "/eigener/pfad/neues-audit.sqlite" }` | Prüft ausgewählte Graphversuche gegen das eingefrorene Elternmodell. Das Audit muss neue Aufgabenfamilien enthalten. |
| `distributed` | Objekt wie unten | Verwendet einen konkret eingerichteten Worker und dessen unabhängiges Audit im USD-gesteuerten Auftragsweg. |

Beispiel für das `code`-Objekt:

```json
{
  "baseline": "/eigener/pfad/baseline.py",
  "training": "/eigener/pfad/code-training.json",
  "ticket": "addition",
  "synthesize": true,
  "require_gain": true
}
```

Die Basis implementiert `solve(x)`. Das Training enthält bewusst offengelegte
Beispiele; seine Eingaben müssen von den Eingaben der unabhängigen Referenz
verschieden sein. Zulässige Tickets sind `addition`, `multiplication`, `sort`
und `logic_and`, jeweils passend zum Verhalten des Solvers. Die Formate und
Prüfschritte stehen in [CODEFLOW-020.md](CODEFLOW-020.md) und
[CODESUCHE-020.md](CODESUCHE-020.md). `require_gain: true` verlangt den
vorgesehenen Verbesserungsvergleich, bevor der Antrag weitergeht.

Beispiel für das `distributed`-Objekt:

```json
{
  "config_root": "/eigener/pfad/ugin-konfiguration",
  "queue_home": "/eigener/pfad/worker-warteschlange",
  "worker": "mein-worker",
  "audit": "/eigener/pfad/worker-audit.sqlite"
}
```

`config_root` und `queue_home` müssen absolute Pfade sein. Der Workername
enthält 1–64 Buchstaben, Ziffern, Unterstriche oder Bindestriche. Registrierung,
Transport und Zugangsdaten werden vorher über den bestehenden Workerweg
eingerichtet; dieses Profil öffnet keine Listener und registriert keine Geräte.
Ein Eintrag allein belegt keine Erreichbarkeit oder GPU-Funktion. Die genaue
Bindung der Trainingsparameter erläutert
[VERTEILTE-TRAININGSPARAMETER-020.md](VERTEILTE-TRAININGSPARAMETER-020.md).

## Einen neuen Lernplan erstellen

Für Forschung oder Code sind zusätzlich `--explore` und eine unabhängige
Referenzsuite erforderlich. Beispiel mit bewusst kleinem Lernbudget:

```bash
export UGIN_LEARNING_HOME=/eigener/neuer/lernordner
./train.sh init --rounds 2 --steps 10 --device cpu \
  --explore \
  --research-reference /eigener/pfad/private-referenz.json \
  --workflow /eigener/pfad/workflow.json
./train.sh workflow-status
```

Die Referenz gehört in einen privaten Datenordner außerhalb des Python-Pakets;
sie darf dem getesteten Solver nicht als Quelldatei zugänglich gemacht werden.
Für reine Architekturversuche genügt `--explore` ohne Forschungsreferenz, wenn
`research_learning` deaktiviert und `code` gleich `null` ist. Ohne Exploration
werden keine neuen Graphversuche für diesen Architekturweg erzeugt.

`init` kopiert die zu bindenden Eingaben in den neuen Lernordner und speichert
Prüfsummen für Profil, Modellkonfiguration und Referenzen. Der Startwunsch bleibt
`stop`. Änderungen an der ursprünglichen Profildatei wirken sich danach nicht
auf diesen Plan aus. Änderungen an seinen gespeicherten Profil- oder
Eingabekopien werden zurückgewiesen. Ein anderes Profil erfordert einen neuen
Lernplan in einem neuen Ordner; `extend` erweitert ausschließlich das vorhandene
Rundenbudget. Initialgewichte lassen sich bei einem neuen Plan mit
`--config /pfad/passende-konfiguration.json --initializer /pfad/modell.npz`
angeben; Konfiguration und Bundle müssen zusammenpassen.

## Status und ein einzelner Workflow-Schritt

```bash
./train.sh workflow-status
./train.sh workflow-tick --seconds 120
./train.sh workflow-status
```

`workflow-status` prüft die eingefrorenen Eingaben und liest nur den gespeicherten
lokalen Zustand. Die JSON-Ausgabe enthält `requested`, `learning_phase`, das
Profil und unter `last_tick` das Ergebnis des zuletzt abgeschlossenen Schritts.
`status_source: local_saved_state_not_live_usd` kennzeichnet ausdrücklich, dass
dabei keine aktuellen USD-Antworten abgefragt werden. `last_tick: null` bedeutet,
dass noch kein vollständiger Schritt gespeichert wurde. `enabled: false`
bedeutet, dass für diesen Plan kein Workflowprofil eingerichtet ist.

`workflow-tick` führt einmalig den bestehenden Ablauf aus: Er kann Prüfungen,
Codesuche und das Vorbereiten beziehungsweise Abfragen konkreter Anträge
auslösen. Er erteilt keine Freigabe und startet keinen neuen Lernsupervisor.
Auch bei einem gestoppten Lernplan lässt sich so ein Antrag gezielt weiterführen.
Der Start-/Stoppwunsch in `request.json` bleibt unverändert.

Der manuelle Schritt besitzt ein Gesamtbudget von 1–300 Sekunden, standardmäßig
120 Sekunden. Er benutzt dieselbe CPU-/RAM-Prozessüberwachung wie die anderen
festen Nebenaufgaben und hält dieselbe `learning.lock` wie der Lernsupervisor.
Bei einem laufenden Supervisor oder einem zweiten manuellen Schritt bricht er
vor dem Arbeitsstart ab. Ein pausierter Supervisor hält die Sperre ebenfalls;
für einen separaten manuellen Schritt muss er zuerst gestoppt und beendet sein.
Im normalen Betrieb schreitet der laufende Supervisor die eingerichteten
Workflows selbst fort. Ein paralleler manueller Aufruf ist dafür nicht nötig.

Nach Ablauf des Budgets beendet die Überwachung den Arbeitsteil. Bereits
gespeicherte Ablaufzustände bleiben erhalten; `workflows.log` enthält die
Diagnose. Der letzte vollständige Status kann dann älter sein als teilweise
erledigte Arbeit. Nach Prüfung der Ursache kann derselbe begrenzte Schritt
erneut aufgerufen werden. Eine Ablehnung im USD ist keine Aufforderung zu einer
automatischen erneuten Freigabeanfrage.

Die normalen Lernbefehle bleiben separat:

```bash
./train.sh start --max-seconds 300
./train.sh status
./train.sh pause
./train.sh resume
./train.sh stop
```

`start` ist hier die ausdrückliche Erlaubnis für den angegebenen begrenzten
Lernlauf. `resume` setzt den Startwunsch eines vorhandenen Supervisors fort;
es startet für sich keinen neuen Hintergrundprozess.

## Eine geprüfte Architektur ausdrücklich übernehmen

Ein Architekturablauf erreicht nach bestandener unabhängiger Bewertung
`reviewed`. Der zugehörige Pfad steht in `last_tick.architectures[].flow`, relativ
zum Lernordner. Die Übernahme verlangt den vollständigen Ablaufpfad und einen
**neuen** Zielordner:

```bash
./train.sh architecture-accept \
  --root /eigener/lernordner/architecture-flows/GEPRUEFTER-ABLAUF \
  --destination /eigener/neuer/graph-lernordner \
  --rounds 2 --steps 10 --device cpu

UGIN_LEARNING_HOME=/eigener/neuer/graph-lernordner ./train.sh status
```

Dieser Befehl ist die ausdrückliche Besitzerentscheidung für den neuen
Lernzweig. Er prüft die eingefrorenen Belege erneut und erstellt den Zweig mit
Graphkonfiguration und geprüften Gewichten. Sein Zustand bleibt `stop`;
Elternplan und aktives Hauptmodell werden nicht ersetzt. Ein abgelehnter Ablauf
kann nicht übernommen werden. Ein vorhandenes fremdes Ziel wird nicht
überschrieben. Die Übernahme wählt keinen Ablauf stillschweigend aus.

Der angenommene Zweig übernimmt derzeit kein Workflowprofil und keine neuen
USD-Berechtigungen. Sein späterer Start ist ein eigener Besitzerbefehl:

```bash
UGIN_LEARNING_HOME=/eigener/neuer/graph-lernordner \
  ./train.sh start --max-seconds 300
```

Details zu Abstammung, unabhängiger Prüfung und Wiederaufnahme stehen in
[ARCHITEKTURFLOW-020.md](ARCHITEKTURFLOW-020.md). Eine Hauptmodellfreigabe bleibt
ein eigener Vorgang.

## Betriebssysteme und Nachweise

Der integrierte Supervisor, die manuellen begrenzten Workflow-Schritte,
Linux-Sperren, Sandboxprüfungen und atomaren Architekturzweige verwenden aktuell
Linux. Windows kann als separater Worker nach seinem eigenen Prüfweg verwendet
werden; dadurch ist dieser Linux-Koordinator noch kein geprüfter Windowsdienst.
GPU-Verfügbarkeit, Netzwerkverbindung und Windows müssen auf den jeweiligen
Geräten praktisch abgenommen werden. Diese Befehle installieren keine Treiber,
aktivieren keinen Systemdienst und starten beim Konfigurieren kein Training.
Die separate CPU-/RAM-Begrenzung tatsächlich arbeitender Worker beschreibt
[WORKERRESSOURCEN-020.md](WORKERRESSOURCEN-020.md).
