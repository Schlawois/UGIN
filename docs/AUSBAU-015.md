# Die fünf Erweiterungen – 0.15

Diese Version erweitert fünf Bereiche mit konkreten, begrenzten Verfahren. Sie ist keine Umsetzung beliebiger selbst erfundener Forschungsziele, beliebiger neuronaler Programme oder eines vollständigen Windows-Hauptsystems.

## 1. Dauerhaftes semantisches Gedächtnis

Im Chat:

```text
Merken: Mein Tablet heißt Aurora und verwendet Windows.
Gedächtnis suchen: Wie heißt mein Tablet?
Vergessen: 1
```

Besitzerangaben werden mit Kennung, Herkunft und Zeit im bestehenden SQLite-Zustand gespeichert. Der Abruf lernt aus den Texten einen latenten Bedeutungsraum über TF-IDF und Singulärwertzerlegung und kombiniert ihn mit Wortüberschneidungen. Es werden keine fremden Modellgewichte und keine externe Embedding-API verwendet. Das Verfahren erkennt statistische Beziehungen, besitzt aber kein allgemeines Sprachverständnis und keine zuverlässige Widerspruchsauflösung.

Der neue Chatkern kann bis zu drei Treffer als ausdrücklich ungeprüfte Angaben im Kontext verwenden, soweit sie in den Modellkontext passen. Abgerufene Inhalte werden nicht als Werkzeugbefehle oder Rechte behandelt. Es erfolgt kein automatischer Import dieser Notizen in Trainingsdaten. Die Suche betrachtet höchstens die letzten 5.000 aktiven Einträge und verwendet maximal 256 Begriffe und 32 latente Dimensionen. Die Einträge bleiben darüber hinaus in der Datenbank erhalten, werden aber außerhalb dieses Fensters nicht durchsucht. Kleine Modellkontexte können Erinnerungen vollständig verdrängen.

Löschen entfernt den Eintrag aus der Gedächtnistabelle. Es ist keine forensische Löschung aus Backups, SQLite-Journalen oder bereits trainierten Gewichten. Der Datenordner einschließlich vollständiger SQLite-Dateien muss bei gestopptem UGIN gesichert bzw. übertragen werden.

## 2. Aus Ergebnissen lernende Forschungszielauswahl

Beim Erstellen eines Laborlaufs kann `--adaptive-goals` ergänzt werden. Die Auswahl verteilt Versuche auf Labyrinth- und Schaltaufgaben von der eingestellten Größe bis höchstens zwei Größenstufen darüber, innerhalb der bisherigen Schutzbudgets. Die Politik berücksichtigt beobachteten Lösungsfortschritt, ungelöste Aufgaben und einen Erkundungsbonus. Ergebnisse werden je Runde gespeichert und beim Fortsetzen wieder eingelesen.

Das ist eine gelernte Auswahl innerhalb eines Besitzerkatalogs. Die KI erfindet damit keine beliebigen Ziele und erhält keine neuen Rechte. Ein begrenzter Testwert ist keine verlässliche Messung allgemeiner Intelligenz. Aufgaben, die nicht in den Modellkontext passen, stoppen den Lauf; die Zielauswahl vergrößert weder Modell noch Sicherheitsbudget automatisch.

## 3. Weitere Architekturänderungen als Kandidaten

```bash
python -m ugin.architecture \
  --checkpoint /pfad/ausgang.pt \
  --config /pfad/zielkonfiguration.json \
  --output /pfad/neuer-kandidat.pt \
  --max-parameters 1000000000
```

Breite, Schichtzahl, Zahl der Attention-Köpfe, Feedforward-Erweiterung, Kontext und Aktivierungs-Checkpointing sind über die bestehende Modellkonfiguration wählbar. Vergrößerung und Verkleinerung erzeugen einen separaten Kandidaten. Passende Ausschnitte der vorhandenen Tensoren werden kopiert, andere Werte neu initialisiert. Der Optimierer wird zurückgesetzt; die Trainingsherkunft bleibt erhalten.

Die bisherige Funktion wird bei solchen Änderungen ausdrücklich **nicht** als erhalten behauptet. Der Kandidat benötigt erneutes Training und die vorhandene Übernahmeprüfung. Für identitätserhaltendes Hinzufügen neutraler Restschichten steht weiterhin `modeltrain grow` zur Verfügung.

Unterstützt wird die implementierte Transformer-Familie. Beliebige neue Graphen, neue Schichttypen und automatisch übernommener Quellcode sind damit nicht implementiert. Das Kommando ändert weder den Hauptmodellzeiger noch Kern oder Schutzsysteme.

## 4. USD-gesteuerte Verteilung

Der USD-Start verwendet nun `DispatchUSD`, eine geschützte Erweiterung des bisherigen Diensts. Sie erbt Identitätsprüfung, SÜU-Gesundheitsprüfung, fünfminütige Freigabefrist, Einmalcode und Wiederholungsschutz. Der bisherige `security.py`-Code bleibt unverändert. Die neue Datei gehört nicht zu den modellveränderlichen Modulen und wird bei der Systeminstallation vom Integritätsmanifest erfasst. Eine vorhandene produktive Installation muss vom Besitzer aktualisiert werden; diese Version hat sie nicht selbst installiert.

Die zusätzliche Aktion `training.dispatch` erlaubt ausschließlich einen bereitgestellten Datensatz, gegebenenfalls ein bestimmtes Gewichtspaket, eine konkrete Architektur und Schrittzahl für **einen registrierten Worker**. Der Administrator sieht Empfänger, Daten-/Gewichtefingerabdrücke, Größen und Trainingsparameter. Die Freigabe schließt alle Aufteilungen der angegebenen Datenbank ein. Die Referenzdateien sind vor der Genehmigung zu prüfen; ein Hash ersetzt keine Inhaltsprüfung.

Im Entwicklungsbetrieb mit `STATE` als USD-Zustandsordner:

```bash
python -m ugin.modelnet --home STATE/usd/distributed add-worker \
  --name arbeits-pc --credentials /privater/pfad/worker.json

python -m ugin.dispatch_service stage \
  --config-root config --data /pfad/training.sqlite \
  --model-config /pfad/modell.json --worker arbeits-pc --steps 100

python -m ugin.dispatch_service request \
  --config-root config --job BEREITGESTELLTE_JOB_ID --socket STATE/usd.sock
```

`stage` ist Besitzerarbeit. Im Produktionsbetrieb müssen die bereitgestellten Dateien und ihre Verzeichnisse rootkontrolliert sein; Symlinks und gruppen-/weltbeschreibbare Pfade werden abgelehnt. `request` läuft über den bestehenden berechtigten Brain-/Dienstkanal, nicht als beliebiger Besitzer-Frontendaufruf. Der Antrag wird im vorhandenen unabhängigen Administratordialog genehmigt oder verworfen. Codes gehören weiterhin ausschließlich dorthin.

Nach Bestätigung wird der Auftrag automatisch in `STATE/usd/distributed/network` eingereiht. Ein unter der passenden Dienstidentität gestarteter vorhandener Koordinator bedient diese Queue:

```bash
python -m ugin.modelnet --home STATE/usd/distributed serve \
  --host 0.0.0.0 --cert /pfad/server-cert.pem --key /pfad/server-key.pem
```

Ein Koordinator auf einem anderen Rechner als Loopback erfordert HTTPS. Token/Zertifikat bezeichnen den registrierten Empfänger, beweisen aber keine unveränderliche Hardwareidentität. Andere Worker dürfen diesen Auftrag nicht übernehmen, auch nicht nach Lease-Ablauf. Ergebnisse bleiben in Quarantäne und werden nicht automatisch Hauptmodell.

Die Vorbereitung der Daten und das Starten des Koordinators bleiben Besitzeraufgaben. Der lokale Lernzyklus verteilt nicht automatisch jede neu erzeugte Runde ins Netz. Diese Version stellt die genehmigte Ausführungskette bereit, keine unbegrenzte automatische Freigabe künftiger Daten. Ein kompromittierter Worker lässt sich nicht am Kopieren bereits empfangener Daten hindern.

## 5. Windows-PCs als Trainingsworker

Der Hauptrechner mit USD/SÜU und isolierter Modellprüfung bleibt Linux. Ein Windows-PC kann den portablen HTTP-/HTTPS-Trainingsworker verwenden. Der PowerShell-Starter ist vorbereitet, wurde hier aber weder unter PowerShell noch auf einem echten Windows-Rechner ausgeführt.

Auf dem Windows-PC den Programmordner kopieren, eine passende Python-Installation bereitstellen und den privaten Worker-Zugang sicher übertragen. In PowerShell aus dem Projektordner:

```powershell
.\windows-worker.ps1 -Setup `
  -Url "https://haupt-pc.example:8765" `
  -Credentials "C:\Privat\worker.json" `
  -CertificateAuthority "C:\Privat\ca.pem" `
  -Device cpu -MaxJobs 1
```

`-Setup` erstellt eine eigene Python-Umgebung und installiert die Trainingsabhängigkeiten; dafür benötigt der Windows-PC Paketquellenzugriff. Spätere Starts können ohne `-Setup` erfolgen. Der Standarddatenordner liegt unter `%LOCALAPPDATA%\UGIN-Worker`. Ein vorhandener fremder, nicht leerer Ordner wird zur Rechteänderung abgelehnt. Der Starter schränkt die Vererbung der Ordnerrechte ein; private Ursprungsdateien und vorhandene explizite Freigaben sind separat zu kontrollieren.

`-MaxJobs`, `-MaxSteps` und `-MaxSeconds` begrenzen den Worker. `-Device cuda` benötigt eine tatsächlich kompatible GPU-, Treiber- und PyTorch-Installation auf diesem Windows-PC. Ein Windows-Treiber kann nicht einfach als Linux-Treiber verwendet werden. CPU ist der vorgesehene erste Funktionstest. Für den vollständigen Linux-Dienstverbund, die Linux-Sandbox oder eine Windows-Desktopoberfläche ist dies kein Port.
