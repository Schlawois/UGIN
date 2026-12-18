# Haupt-PC, Arbeitsrechner und übertragbarer Ordner

Der Haupt-PC besitzt die Warteschlange, Datensätze, Zugangsverwaltung und eingegangenen Ergebnisse. Ein Worker holt einen explizit eingestellten Trainingsauftrag, trainiert seine eigene Kandidatenkopie und gibt einen Checkpoint zurück. Auch der Haupt-PC selbst kann der erste und einzige Worker sein. Weitere Rechner können später unterschiedliche Aufträge gleichzeitig abarbeiten.

Das ist **Auftragsverteilung**, keine Addition aller Rechner-RAMs und kein gemeinsames synchrones Gradientenupdate. Unabhängig trainierte Gewichte werden nicht einfach gemittelt oder ungeprüft zu einem Hauptmodell vereinigt. Ohne Initialisierung starten neue Aufträge mit eigenen Zufallsgewichten. Seit 0.12 ist Weitertraining aus einem eigenen Tensorpaket mit `--initialize-bundle` möglich; der Optimierer startet dabei neu. [Bedienung und Herkunftsprüfung](MODELLUEBERNAHME-012.md). Lokal kann ein vollständiger Checkpoint mit `--resume` fortgesetzt werden.

## Ein Ordner für die veränderlichen Daten

```text
UGIN-OneBrain/
  ugin/                    Programmcode
  config/                  Konfiguration und geschützte Vorgaben
  UGINDATA/
    ugin-home.json          dauerhafte Identität, relative Unterordner
    state/                 bisheriger UGIN-Zustand und Gedächtnis
    datasets/              eigene Datensätze
    models/                ausgewählte Modellkopien
    runs/                  Training und Checkpoints
    reports/               Auswertungen und Fehlerlisten
    network/               Haupt-PC-Warteschlange, Worker-Zugänge, Resultate
    workers/               lokale Arbeitskopien und Protokolle
```

`bash start-portable.sh` startet nach der normalen Installation den bisherigen Linux-Entwicklungsmodus mit `UGINDATA/state`. Alternativ `UGIN_HOME` auf einen beliebigen eigenen Datenordner setzen; ein explizites `--state` hat Vorrang. Ohne diese Einstellung bleibt der bisherige Standardpfad `~/.local/share/ugin-onebrain-v010` erhalten, damit vorhandene Daten nicht still verschwinden. Es erfolgt kein automatischer Import alter Daten.

Für einen Umzug alle UGIN-Prozesse, Trainingsläufe und Netzwerkdienste beenden. Dann den gesamten Programmordner einschließlich `UGINDATA` kopieren und auf dem Zielrechner eine neue Python-Umgebung installieren. Betriebssystemspezifische `.venv`-Verzeichnisse und alte Socketdateien nicht übernehmen. Ein vorhandener alter Zustand kann bei beendeten Diensten in das noch leere `UGINDATA/state` kopiert werden. Die SQLite-Dateien einschließlich eventuell vorhandener Begleitdateien zusammen behalten; niemals eine laufende Datenbank durch einzelne Dateikopien migrieren.

Der neue Haupt-PC liest dieselbe Warteschlange aus relativen Pfaden. Worker müssen auf seine neue Adresse/Zertifikatsidentität eingestellt werden. Alten und neuen Haupt-PC nicht gleichzeitig aus Kopien derselben Warteschlange betreiben. Abgelaufene Aufträge können neu vergeben werden; alte Ergebnisse werden dann abgewiesen. OS-Dienstkonten, Root-Installation, Firewall und Systemdienste sind nicht Bestandteil eines portablen Datenordners und müssen separat eingerichtet werden. Der bestehende Desktop-/Sicherheitsdienstverbund setzt Linux voraus; ein kompletter Windows-Port ist nicht geliefert.

## Ein Rechner zum Einstieg

Nach Installation der optionalen Trainingsabhängigkeit und Vorbereitung des Demo-Datensatzes gemäß [Modellanleitung](MODELL-011.md):

```bash
python -m ugin.modelnet --home ./UGINDATA add-worker --name mein-pc --credentials ./UGINDATA/worker-mein-pc.json
python -m ugin.modelnet --home ./UGINDATA submit --data UGINDATA/datasets/demo.sqlite --config config/model/smoke.json --steps 20
python -m ugin.modelnet --home ./UGINDATA serve
```

Das letzte Kommando läuft im Vordergrund und bindet nur `127.0.0.1:8765`. In einem zweiten Terminal:

```bash
python -m ugin.modelnet --home ./UGINDATA worker --url http://127.0.0.1:8765 --credentials ./UGINDATA/worker-mein-pc.json
python -m ugin.modelnet --home ./UGINDATA status
```

Ein Worker-Aufruf bearbeitet genau einen Auftrag oder meldet `idle`. Kein versteckter Hintergrunddienst. Das Trainingsprotokoll bleibt in `workers/<Auftrag-und-Versuch>/training.log`. Ergebnisse landen unter `network/results` und bleiben **Quarantäne-Kandidaten**, ohne automatische Ausführung, Übernahme oder Freigabe durch den Selbstschutz. Eine Prüfsumme bestätigt die Übertragung, nicht die Richtigkeit des Trainings.

## Weitere Rechner über das Netz

Für jeden weiteren Rechner einen eigenen Zugang mit `add-worker` erzeugen. Nur dessen Zugangsdokument privat auf diesen Rechner übertragen; nie die ganze Haupt-PC-Zugangsverwaltung verteilen. Die Worker installieren denselben UGIN-Code und eine passende PyTorch-Version selbst. Der Server verteilt keine Python-Programme und nimmt keine Shellbefehle als Auftrag an.

Remote-Verbindungen erfordern HTTPS. Ein erreichbarer DNS-Name bzw. die IP muss zum Zertifikat passen. Mit bereitgestelltem Zertifikat und privatem Schlüssel:

```bash
python -m ugin.modelnet --home ./UGINDATA serve --host 0.0.0.0 --port 8765 --cert /pfad/server-cert.pem --key /pfad/server-key.pem
python -m ugin.modelnet --home ./WorkerDaten worker --url https://haupt-pc.example:8765 --credentials ./worker-zugang.json --ca /pfad/vertrauensanker.pem --device cuda
```

Diese Namen/Pfade sind Platzhalter. Bei öffentlich vertrauenswürdigem Zertifikat kann `--ca` entfallen. Es gibt keinen Schalter zum Abschalten der Zertifikatsprüfung. Private Schlüssel bleiben auf dem Haupt-PC. Für einen Rechnerwechsel Zertifikat/Adresse passend neu einrichten. Lokale HTTP-Verbindungen sind ausschließlich für Loopback zugelassen. Ein LAN oder privater VPN-Tunnel ist der vorgesehene erste Einsatz; öffentliche Internetfreigabe, Routerweiterleitung und produktive Härtung sind nicht eingerichtet oder geprüft.

Ein Worker kann eigene Limits setzen: `--max-steps`, `--max-parameters`, `--max-context`, `--max-seconds` (Standard eine Stunde). Der Server begrenzt Uploads mit `--max-result-bytes` (Standard 2 GiB); große Modelle mit Optimierer brauchen eventuell mehr. Das ist keine automatische Ressourcenoptimierung. Der Dienst begrenzt gleichzeitige Verbindungen auf 32 und I/O-Wartezeiten auf 30 Sekunden. Eine weitergehende Mehrbenutzer-, Speicherquoten- und öffentliche DoS-Absicherung fehlt.

## Autorität und Abbruch

Anmeldung mit separatem hochentropischem Bearer-Token je Worker, serverseitig nur dessen Hash. Jeder Auftrag hat zusätzlich eine zeitlich begrenzte Zuweisung. Heartbeats erneuern sie; nach 120 Sekunden ohne Erneuerung kann der Auftrag neu vergeben werden. Falsche, abgelaufene oder fremde Zuweisungen dürfen weder Daten abrufen noch Ergebnisse abgeben. Unterbrochene HTTP-Übertragungen werden nicht automatisch fortgesetzt. Lokale Checkpoints bleiben für manuelle Wiederaufnahme erhalten.

```bash
python -m ugin.modelnet --home ./UGINDATA cancel --job AUFTRAGSKENNUNG
python -m ugin.modelnet --home ./UGINDATA revoke-worker --name rechnername
```

Ein normaler Worker beendet sein Training, wenn die Erneuerung scheitert oder sein Zeitbudget abläuft. Ein manipulierter entfernter Rechner lässt sich damit nicht physisch stoppen; der Haupt-PC weist seine weitere Kommunikation und Ergebnisse ab. Bereits übertragene Daten lassen sich nicht zurückholen. Verteilt wird nur der ausdrücklich eingestellte Datensatz, nicht das gesamte Gedächtnis, Kernmanifest oder Zugangsmaterial. Dieser Datensatz enthält derzeit auch seine Prüfsplits; gegenüber dem Worker sind sie nicht geheim.

Diese Schnittstelle wird vom **Besitzer** ausdrücklich gestartet und mit konkreten Aufträgen befüllt. Sie ist nicht als Werkzeug für autonome Modellaufrufe registriert und erhält keinen Zugriff auf USD-Codes. Automatische Auftragsvergabe durch UGIN unter USD-Freigabe ist noch nicht integriert. Kern, SÜU, USD und Selbstschutz wurden nicht für das Netzwerk gelockert; sie schützen allerdings nicht automatisch den separat gestarteten Trainingsdienst. Eine produktive Anbindung an deren Freigabe- und Prüfwege bleibt erforderlich.
