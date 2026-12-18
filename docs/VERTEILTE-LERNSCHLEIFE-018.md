# Lernschleife mit USD-gesteuerten Workern: 0.18.0

## Tatsächlich implementiert

Die Besitzer-Lernschleife kann erzeugte Trainingsrunden automatisch bereitstellen, beim USD beantragen und nach Freigabe an einen bereits registrierten Worker übergeben. Die Rückkehr des Ergebnisses führt über einen Prüfsummenabgleich und eine unabhängige Modellprüfung in der vorhandenen Sandbox. Danach folgen die Weltprüfungen und das Laborgedächtnis. Das Hauptmodell wird nicht automatisch aktiviert.

Ein negatives Leistungsurteil erlaubt weitere Laborrunden innerhalb des Besitzerbudgets. Die Folgerunde verwendet das von der vorherigen unabhängigen Prüfung exportierte Tensor-Bundle. Dadurch bleibt die vollständige Trainingsherkunft erhalten. Ein positives Leistungsurteil hält zur Besitzerentscheidung an.

Dies schließt den Softwareweg für den lokal zugriffsberechtigten Besitzer-Koordinator. Eine produktive Einrichtung mit getrennten Betriebssystemkonten und Windows- oder mehreren physischen Rechnern ist damit nicht abgenommen.

## Voraussetzungen

- Vorhandenes Labor aus `ugin.modelcycle create`, unabhängiger Prüfkorpus und Modellregistry.
- Laufender USD mit `DispatchUSD`, SÜU und unabhängigem Admin-Freigabekanal.
- Bereits registrierter Worker und laufender, passend abgesicherter Queue-Server. Außerhalb Loopback bleibt HTTPS erforderlich.
- Die Koordination darf auf den Bereitstellungsbereich und die lokale USD-Queue zugreifen; die Queue liegt bei `USD_DATENROOT/usd/distributed`. Der `--dispatch-home`-Pfad bezeichnet dieses Verzeichnis, nicht dessen Unterordner `network`.
- Der aufrufende Prozess muss für USD-Anträge OS-seitig berechtigt sein. Das Skript erweitert keine Rechte. Im Entwicklungsbetrieb können die Prozesse unter dem konfigurierten gemeinsamen Benutzer laufen. Im Produktionsbetrieb bleibt die Bereitstellung root-kontrolliert; eine separat eingerichtete Administrator-Koordination ist erforderlich. Den Brain-Dienst dafür nicht pauschal als root ausführen.

## Start und Fortsetzung

Mit Python aus der Trainingsumgebung im Projektordner, mit tatsächlichen lokalen Pfaden:

```bash
python -m ugin.modelcycle run \
  --root /pfad/zum/labor \
  --registry /pfad/zur/registry \
  --dispatch-config /pfad/zur/usd-config \
  --dispatch-home /pfad/zum/usd-datenroot/usd/distributed \
  --dispatch-worker registrierter-worker \
  --usd-socket /pfad/zum/usd.sock \
  --watch-dispatch --wait-seconds 600
```

Mit `--watch-dispatch` verfolgt derselbe Aufruf ausstehende Aufträge in Abständen von bis zu fünf Sekunden. Das Wartebudget ist begrenzt; die bestehenden separaten Prüfzeitbudgets gelten weiterhin. Ohne dieses Flag führt ein Aufruf bis zur nächsten Warteposition. Nach Ablauf des Wartebudgets setzt derselbe Befehl dieselbe Runde fort. Eine neue Runde innerhalb des Laborbudgets wird automatisch vorbereitet und separat beantragt; eine alte Freigabe gilt nicht für andere Daten oder Empfänger.

`STOP` im Laborordner beendet die lokale Koordination. Ein bereits an den Worker übergebener Auftrag wird dadurch nicht automatisch widerrufen; dafür muss der vorhandene Queue-Abbruchweg verwendet werden. Ablehnung/Timeout stoppt die betreffende Übergabe ohne Ersatzantrag. Der Besitzer kann bewusst ein neues Experiment erstellen. Ein als verteilt gestartetes Labor wechselt bei fehlenden Dispatch-Argumenten nicht stillschweigend zu lokalem Training.

## Prüfgrenzen

Der Koordinator übernimmt nur einen abgeschlossenen Auftrag mit passender Kennung, Empfänger, Datensatz, Konfiguration, Schrittbudget und Initialisierungsbundle. Der Ergebnisname muss Job-ID und SHA-256 enthalten; die kopierte Datei muss diese Prüfsumme tatsächlich haben. Das bestätigt die Zuordnung, nicht die Leistungsfähigkeit oder Ehrlichkeit des Workers. Deshalb prüft anschließend die unabhängige Sandbox Kandidat, Trainingshistorie und fachübergreifende Leistung anhand lokal zurückgehaltener Auditdaten. Erst nach dieser Prüfung folgen die Weltmessungen.

Die Auditdatenbank wird nicht mit dem Trainingsauftrag verschickt. Die Trainingsdatenbank enthält weiterhin ihre eigenen Trainings-, Validierungs- und Sealed-Splits; diese sind dem Worker zugänglich und ersetzen deshalb nicht den unabhängigen lokalen Prüfkorpus.

Unterbrechungen erhalten die vorbereitete Runde. Geänderte Daten, Empfänger oder Einstellungen werden abgewiesen. Bei ungewissem Ausgang einer Antragstellung, verbliebener Prozesssperre oder unterbrochener Ergebniskopie ist Besitzerprüfung erforderlich. Es gibt keine automatische Wiederholung einer möglicherweise bereits ausgeführten Freigabe.

## Weitere angefragte Bereiche

| Bereich | Stand |
|---|---|
| Erzeugte Runde → USD → Worker → unabhängige Prüfung | Implementiert und mit zwei echten lokalen Worker-Runden geprüft; Produktionsrechte müssen eingerichtet sein. |
| Freie Forschungsgebiete und selbst entwickelte verlässliche Prüfer | Weiterhin offen. Die vorhandene Zielwahl bleibt ein vorgegebener Katalog. Es wurde kein freier Entdeckungsmechanismus vorgetäuscht. |
| Beliebige neue Modellarchitekturen | Weiterhin offen. Die vorhandenen Umbauten bleiben innerhalb der implementierten Transformer-Familie. |
| Linux-CPU | Tatsächlicher Optimierungsschritt und lokaler Workerbetrieb geprüft. |
| GPU | GTX 950M außerhalb der Sandbox erreichbar. Tatsächlicher UGIN-Optimierungsschritt und fünf Schritte des vollständigen Trainers mit CUDA 12.4/PyTorch 2.6 bestanden. Kein Nachweis großer Modelle oder eines Langzeitbetriebs. |
| Windows | Windows/PowerShell hier nicht verfügbar; vorhandener Starter nicht praktisch abgenommen. |
| Mehrere physische PCs | Nur ein Linux-PC verfügbar; Loopback-Workerprüfung ist kein Mehrrechnernachweis. |

Die offenen Forschungsanforderungen lassen sich nicht durch einen erfolgreichen Infrastrukturtest als erledigt bewerten.

## GPU-Umgebung auf diesem PC

Die ursprüngliche CPU-Umgebung bleibt erhalten. Zusätzlich wurde im Arbeitsbereich `work/gpu-env` eine getrennte Umgebung mit PyTorch 2.6.0+cu124 eingerichtet. Die Paketauswahl folgt den [offiziellen PyTorch-Installationsangaben](https://docs.pytorch.org/get-started/previous-versions/). Der gemessene Build enthält `sm_50`, passend zur tatsächlich abgefragten Compute Capability 5.0 der GTX 950M. Die GPU besitzt laut Treiber 4096 MiB Speicher.

Das positive Ergebnis stammt aus einem gesondert erlaubten Lauf außerhalb der normalen Codex-Sandbox. Innerhalb der Sandbox waren NVIDIA-Gerätedateien nicht sichtbar. Eine dort fehlgeschlagene GPU-Abfrage ist daher kein Treiberdefekt. Es wurde kein Treiber ersetzt. GPU-Training benötigt weiterhin einen Prozess mit tatsächlichem Gerätezugriff.

Für eigene Läufe kann der Python-Interpreter dieser separaten Umgebung mit dem bestehenden `ugin.modeltrain train --device cuda --precision float32` bzw. `ugin.modelnet worker --device cuda` verwendet werden. Die mitgelieferten Modell- und Datensatzpfade müssen zum eigenen Experiment passen. Die 5-GB-Python-Umgebung und lokale Testgewichte werden nicht ins Quell-ZIP aufgenommen. Der kleine GPU-Test verändert weder Liefergewichte noch das aktive Hauptmodell.
