# Private lokale USD-Übergabe, v020

Der Lerner kann einen konkreten Trainingsdatensatz und optional ein Modellbundle
über den authentisierten Unix-Socket beim USD ablegen. Dafür benötigt er keinen
Schreibzugriff auf die Sicherheitskonfiguration oder die private Worker-Warteschlange.
Die Ablage erteilt keine Freigabe. Anschließend bleibt der bestehende Antrag
`training.dispatch` mit unabhängiger Einmalcodebestätigung erforderlich.

Die Erweiterung liegt in `ugin/dispatch_staging.py`; `DispatchUSD` bindet ihre
festen Operationen ein. Identität, Replayprüfung und Anfragerate werden mit derselben
Nachrichten-ID durch den ursprünglichen USD geprüft. Nur Brain- und Admin-Identität
dürfen die Operationen aufrufen; die reine Besitzer-Identität erhält dadurch keine
zusätzliche Schnittstelle. Vor Zugriffen wird die unabhängige Integrität geprüft.
Die geschützten `security.py`, `common.py` und die Richtliniendateien bleiben unverändert.

## Ablageprotokoll

| Operation | Parameter | Wesentliche Antwort |
|---|---|---|
| `training.stage.begin` | `job` als neue 32-stellige Hex-ID, `manifest` als vollständiges bestehendes Dispatch-Manifest | `job`, `status: uploading`, `manifest_sha256`, `chunk_bytes` |
| `training.stage.chunk` | `job`, `file`, `offset`, kanonisches Base64 in `data`, SHA-256 der dekodierten Bytes in `sha256` | `job`, `file`, `next_offset` |
| `training.stage.status` | `job` | `job`, `status`, `manifest_sha256`, `offsets`, `chunk_bytes`; bei wirklich fehlendem Verzeichnis ausschließlich `job`, `status: missing` |
| `training.stage.finalize` | `job`, erwarteter `manifest_sha256` | `job`, `status: staged`, unverändertes `manifest`, `manifest_sha256`, `dispatch_approved: false` |
| `training.stage.abort` | `job` | `job`, `status: aborted` oder `missing` |

Erlaubte Dateinamen sind ausschließlich `data.sqlite` und, wenn im Manifest
angekündigt, `initialize.npz`. Jeder Abschnitt beginnt exakt am bisherigen
Dateiende. Es gibt keine freien Pfade, Schreibbefehle oder ausführbaren Uploads.
Die vollständigen Größen und Hashes werden bei der Finalisierung und erneut vor
der Dispatch-Freigabe geprüft. Fertige Nutzdateien haben Modus `0400`.

Ein verlorener Schreibaufruf wird zuerst mit `status` abgeglichen. Ein bekannter
Job, unveränderter Manifesthash und die tatsächlich gespeicherten Offsets erlauben
die Fortsetzung. Ein teilweise angelegtes, inkonsistentes Verzeichnis gilt nicht
als `missing`; es erfordert Prüfung. Der Client schreibt seinen ungewissen Zustand
vor dem RPC. Änderungen an seinen Ausgangsdateien verhindern die Fortsetzung.

`abort` darf nur der ursprüngliche Ablagebesitzer oder der Administrator verwenden.
Ein noch `pending`, `challenged` oder `executing` geführter Dispatch-Antrag sperrt
diese Löschung. Erst die ausdrückliche Beendigung des Antrags erlaubt anschließend
die Bereinigung. Bereits an einen Antrag gebundene Job-IDs können nicht für eine
neue Ablage wiederverwendet werden, auch nach Ablehnung oder Bereinigung.

## Grenzen und Zugriffsschutz

- Maximal 32 KiB dekodierte Nutzdaten pro Abschnitt. Dies bleibt einschließlich
  Base64 und JSON innerhalb des unveränderten IPC-Limits von 65.536 Bytes.
- Maximal 32 MiB Datensatz plus Initializer pro automatisch abgelegtem Auftrag.
  Größere, ausdrücklich vom Eigentümer vorbereitete Aufträge verwenden weiterhin
  den vorhandenen administrativen Ablageweg.
- Höchstens vier unfertige und insgesamt 16 gleichzeitig gespeicherte Ablagen;
  höchstens 128 MiB reservierte Nutzdaten über alle Ablagen.
- Das bestehende geschützte Limit von 40 USD-Anfragen pro Minute gilt unverändert.
  Der inkrementelle Client taktet Übertragungsaufrufe und behandelt eine erreichte
  Rate als Wartezustand. Große Dateien können deshalb längere Zeit benötigen.

Der USD erzeugt seine neue eigene Wurzel sowie das private Ablageverzeichnis mit
Modus `0700`. Bestehende unsichere Wurzeln werden nicht automatisch umberechtigt.
Im Produktionsmodus müssen die inneren Pfade dem USD-Prozess gehören und dürfen
nicht gruppen- oder fremdschreibbar sein. Oberhalb der USD-Wurzel sind entsprechend
geschützte Root-eigene Vorfahren erforderlich. Symlinks, Hardlinks und unerwartete
Dateien werden abgewiesen. `O_NOFOLLOW`, feste Dateinamen und eine Dateisperre
schützen die Dateizugriffe zusätzlich. Eine produktive Dienstkonfiguration mit
restriktiver `UMask=0077` muss auch die private Queue und ihre Unterordner schützen.

Portable Tests mit derselben Benutzerkennung können die Protokollprüfung und die
Dateirechte prüfen, aber keine Trennung zweier realer OS-Dienstidentitäten beweisen.
Produktive Pfadregeln werden in den Tests ausdrücklich auf unerlaubten Vorfahren
und Schreibrechten geprüft. Ein echter Systemdienstaufbau ist dafür eine separate
Abnahme.

## Bereinigung nach erfolgreicher Übergabe

Nach `Queue.submit` und dem atomar geschriebenen Dispatch-Beleg vergleicht der USD
den dauerhaft gespeicherten Queue-Auftrag mit dem genehmigten Manifest. Er prüft
Größen und SHA-256 der bereits in die private Queue kopierten Daten und gegebenenfalls
Gewichte. Erst danach wird das doppelte Ablageverzeichnis atomar als zur Bereinigung
freigegeben markiert und seine bekannten Dateien werden entfernt.

Ein Absturz während der anschließenden Löschung hinterlässt einen privaten Marker,
den der nächste gesperrte Ablagezugriff sicher fertig bearbeitet. Bei beschädigter
Queue-Kopie bleibt die ursprüngliche Ablage erhalten. Ein Bereinigungsfehler nach
bereits erfolgreicher Übergabe verwandelt den genehmigten Queue-Auftrag nicht in
einen scheinbar fehlgeschlagenen Auftrag; der USD protokolliert den Prüfbedarf.
Dispatch-Beleg und Statusabfrage funktionieren weiter, nachdem die doppelten Bytes
entfernt wurden. Es werden keine zusätzlichen, unbegrenzt wachsenden Ablagearchive
erzeugt; die Bindung alter Job-IDs bleibt in der bereits vorhandenen Approval-DB.

Die Ablagequote betrifft diesen Übergabebereich. Die bestehenden dauerhaft
genehmigten Datensätze, Ergebnisse und Auditdaten der Worker-Warteschlange haben
ihren eigenen Lebenszyklus und werden durch diese Bereinigung nicht gelöscht.

## Rückgabe quarantänisierter Ergebnisse

`training.result.info` erhält `{request}` und liefert unter anderem `job`, `bytes`,
`sha256`, `manifest`, `spec`, `chunk_bytes`, `status: quarantined` und
`result_requires_assessment: true`.

`training.result.chunk` erhält `{request, offset, length, sha256}`. `sha256` ist
der erwartete Hash der vollständigen Ergebnisdatei; `length` beträgt höchstens
32 KiB. Die Antwort enthält `job`, `sha256`, `offset`, `next_offset` und Base64-`data`.
Es gibt keine freie Datei- oder Verzeichnisauswahl.

Beide Operationen verlangen den ursprünglichen Antragsteller oder Administrator,
einen ausgeführten `training.dispatch`, den passenden privaten Beleg, den genau
gebundenen Empfänger und einen abgeschlossenen Queue-Auftrag. Jobkonfiguration,
Datensatz, Schritte, Trainingsparameter und Initializer müssen dem genehmigten
Manifest entsprechen. Ergebnisdateien sind auf 2 GiB begrenzt; ihr vollständiger
Hash und ihre Dateiidentität werden vor der Ausgabe geprüft. Ein kleiner Cache
verwendet Geräte-, Inode-, Größen-, Änderungs- und Metadatenzeit; jede Änderung
erzwingt eine erneute Prüfung. Der Client prüft schließlich den vollständigen
empfangenen Hash und führt das Ergebnis der unabhängigen Modellprüfung zu.
Diese Schnittstelle lädt kein Modell und aktiviert keinen Kandidaten.

## Gemeinsame Prüfung freigegebener Forschungsdaten

`datasets.check` erhält `{ids: [...]}` mit 1–256 unterschiedlichen gültigen IDs.
Die Antwort enthält ausschließlich `{datasets: [{id, status, digest}, ...]}`.
`status` ist `active` oder `revoked`; `digest` stammt aus der vorhandenen,
integritätsgeprüften Datensatzfreigabe. Jeder Datensatz wird durch die ursprüngliche
USD-Lesefunktion geprüft. Fehlende, beschädigte oder widersprüchliche Einträge
führen zur Ablehnung der gesamten Abfrage. Die Antwort enthält keine Trainingszeilen
und erteilt keine Freigabe. Damit kann die Lernschleife viele bereits lokal
gesicherte Datensätze mit wenigen USD-Anfragen auf laufenden Widerruf prüfen.

Die Regressionstests liegen in `tests/test_dispatch_staging020.py`: Identität,
Replay, unverändertes Ratenlimit, Größen- und Speicherquoten, genaue Abschnitte,
optionale Initializer, Symlink-/Hardlink-/Manipulationsabwehr, echte Unix-Socket-
Übertragung, verlorene Antworten, unabhängige Admin-Bestätigung, Ergebnisbindung,
geschützte Rückgabe, Widerrufsstatus und mehr als 16 aufeinanderfolgende genehmigte
Aufträge. Die SÜU-Gesundheit wird dabei ausdrücklich als Testfixture bereitgestellt;
die RPCs, Hashprüfungen, Dateizugriffe und USD-Freigaben werden tatsächlich ausgeführt.
