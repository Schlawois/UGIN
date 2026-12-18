# Ressourcenbegrenzung eigenständiger Worker

Der feste Trainingsweg von `modelnet.work_once` wird jetzt auch auf dem
Workerrechner begrenzt. Zuvor galten dort Schritt-, Modellgrößen-, Kontext- und
Laufzeitbudgets, aber keine CPU-/RAM-Überwachung. Der Worker startet weiterhin
ausschließlich den vorhandenen Trainer mit einer Argumentliste ohne Shell.
Auftragsfreigabe, Dataset-Prüfsumme, Initialgewichte und Ergebnisprüfung bleiben
Bestandteil des bestehenden Ablaufs.

## Linux

Der Start führt über `ugin.resourcechild --operation train`. Das setzt die
vorhandene lokale Compute-Sperre, CPU-Affinität, Threadanzahl und niedrigere
Priorität. Ein neuer Monitor verwendet die vorhandene `CPUQuota` für maximal
50 % der verfügbaren CPU-Kapazität im zeitlichen Mittel. Er summiert den
beobachtbaren Prozessbaum und beendet die Arbeit, wenn dessen RSS das
RAM-Budget überschreitet. Das Budget beträgt 50 % des physischen RAM abzüglich
einer Reserve für den Workercontroller. Bei passenden CPU-Laufzeiten kommt
zusätzlich die bestehende Grenze für den virtuellen Adressraum zum Einsatz;
CUDA-Laufzeiten reservieren große virtuelle Bereiche und werden über RSS
überwacht.

Diese Abtastung ist keine kernelgenaue cgroup-Obergrenze: kurzzeitige Spitzen
zwischen Messpunkten sind möglich. Die CPU-Drosselung verwendet Stop/Continue
für die feste Trainer-Prozessgruppe. Die RAM-Beobachtung und die Bereinigung
erfassen zusätzlich sichtbare Nachfahren. Weitere lokale feste Lernaufgaben
teilen die vorhandene Compute-Sperre pro Unix-Benutzer.

## Windows

`ugin.windowsworkerchild` richtet vor dem Torch-Import ein natives Windows
Job Object ein. Die CPU-Hardcap ist 5000 von 10000, also höchstens 50 %;
bei einem bereits begrenzenden übergeordneten Job kann die effektive Grenze
strenger sein. Microsoft beschreibt diese Einheit und die Vererbung an
untergeordnete Jobs in der
[CPU-Rate-Control-Dokumentation](https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-jobobject_cpu_rate_control_information).

Das Job-Speicherlimit beträgt 50 % des physischen RAM minus 64 MiB Reserve.
Windows zählt hier den für den Job zugesagten Speicher (*committed memory*),
nicht denselben RSS-Wert wie Linux. Die Grenze gilt für die zugeordneten
Prozesse zusammen. Grundlage ist Microsofts Beschreibung von
[JOBOBJECT_EXTENDED_LIMIT_INFORMATION](https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-jobobject_extended_limit_information).

Das Job Object erlaubt keinen expliziten Ausbruch. Sein nicht vererbter Handle
bleibt im festen Trainerprozess offen; `KILL_ON_JOB_CLOSE` beendet beim Ende
dieses Prozesses auch die Job-Nachfahren. Ein Mutex serialisiert diese Worker
innerhalb derselben Windows-Sitzung. Verweigert Windows das Job Object, eine
Grenze oder die Prozesszuordnung, startet der Trainer nicht. Es gibt keinen
unbegrenzten Ersatzweg. Details zu Job-Vererbung und Handle-Lebensdauer stehen
in Microsofts [Job-Objects-Dokumentation](https://learn.microsoft.com/en-us/windows/win32/procthread/job-objects).

Die native API-Konfiguration und ihre Fehlerwege sind mit kontrollierten
API-Nachbildungen geprüft. **Eine tatsächliche Windows-Geräteabnahme ist damit
nicht erfolgt.** Insbesondere vorhandene übergeordnete Job Objects oder
Remote-Desktop-Konfigurationen können die Einrichtung verweigern; dies muss
auf dem konkreten Gerät geprüft werden.

## GPU, Temperatur und Fehler

Der Worker gibt nun immer einen eigenen `--control-dir` an den festen Trainer.
Damit wird dessen vorhandene Begrenzung des Torch-CUDA-Allocators auf 85 %
auch in diesem Weg aktiviert. Dies ist eine Grenze für die Speicherverwaltung
dieses Torch-Prozesses und keine globale Garantie für sämtliche GPU-Nutzer.

Verfügbare NVIDIA-Temperaturen werden über `nvidia-smi` gelesen, unter Linux
zusätzlich die vorhandenen CPU-Sensoren. Ab 90 °C wird pausiert (seit 26.10.2026 auf Besitzerwunsch 90 °C statt 85 °C, siehe ENTSCHEIDUNGEN.md Nr. 11); bei höchstens
75 °C darf die Arbeit weitergehen. Unter Windows erfolgt die Temperaturpause
an einer kooperativen Trainingsschrittgrenze. Fehlende Sensorwerte sind im
Bericht erkennbar und gelten nicht als gemessene sichere Temperatur.

Ein verlorener Auftrag, erschöpftes Zeitbudget oder RAM-Überschreitung beendet
die Arbeit und verhindert den Ergebnisupload. Das Zeitbudget muss endlich,
positiv und höchstens 86400 Sekunden groß sein. Es wird nicht durch eine
Temperaturpause oder durch Warten auf die Compute-Sperre verlängert.

## Pause und Stopp über den authentifizierten Auftrag

Der Besitzer-/USD-Koordinator kann `Queue.control(job, desired)` mit genau
`run`, `pause` oder `stop` setzen. Die Entscheidung wird getrennt vom
unveränderten Trainingsmanifest in `job_controls` gespeichert. Der
Worker-HTTP-Dienst bietet keinen Aufruf zum Erteilen dieser Steuerrechte an.
Ein Worker erhält nur die Steuerentscheidung seines eigenen noch gültigen
Auftrags über den bereits authentifizierten `/renew`-Kanal.

Der Worker fragt diesen Kanal alle zwei Sekunden ab. Das ist das Abfrageintervall
bei erreichbarem Server, keine garantierte Netzwerklatenz. Pause wird mit einer
eventuell nötigen Temperaturpause kombiniert. Der Monitor darf eine
Besitzerpause nicht durch ein eigenes `run` ersetzen. Ein pausierter Auftrag
wird weiter erneuert; neue pausierte Aufträge werden nicht beansprucht. Der
Zustand bleibt auch nach einem Neustart der Warteschlange gespeichert.

Stopp setzt den Auftrag sofort auf `cancelled`. Daten- und Ergebniszugriffe
sind dann gesperrt, und `run` kann diesen Auftrag nicht wiederbeleben. Der
ursprüngliche, noch nicht abgelaufene Lease darf über `/renew` weiterhin die
Stoppentscheidung erfahren. Der feste Trainer versucht daraufhin, seinen
aktuellen abgeschlossenen Schritt lokal zu speichern und zu enden. Nach
spätestens 15 weiteren Sekunden beziehungsweise dem früheren Gesamtzeitlimit
beendet der Monitor den Prozess. `forced_stop` zeigt an, ob dieser erzwungene
Abbruch nötig war; in diesem Fall ist ein neuer lokaler Checkpoint nicht
garantiert. Der gestoppte Versuch lädt kein Ergebnis hoch und aktiviert kein
Modell. Ein erneuter Lauf nach Stopp benötigt einen neuen konkreten Auftrag.

## Bericht und Abnahme

Jeder lokale Worker-Versuch erhält neben `training.log` eine `resources.json`:

```text
WORKERDATEN/workers/AUFTRAG-VERSUCH/resources.json
```

Die Datei nennt Betriebssystem, Begrenzungsverfahren, CPU-/RAM-Anteile,
RAM-Grenze, letzte Temperaturinformationen und den Zustand `starting`,
`running`, `completed`, `stopped` oder `failed`. Linux ergänzt gemessenen Spitzen-RSS
und Prozessbaumwerte; Windows ergänzt die tatsächlich eingerichteten nativen
Grenzen aus `control/windows-limits.json`. Ein Ressourcenbericht bewertet
keine Modellqualität und ersetzt keine unabhängige Ergebnisprüfung.

Für einen kurzen lokalen Funktionstest ohne Server oder Zugangsdaten bleibt
der bestehende Abnahmebefehl verwendbar:

```bash
python -m ugin.workercheck --output /eigener/neuer/worker-test --device cpu --steps 1
```

Die ursprüngliche Worker-Trainingsphase dieses Tests verwendet jetzt die neue
Begrenzung. Das separate anschließende Reload-/Resume-Smoke-Testprogramm
prüft weiterhin einen einzelnen weiteren Trainerschritt. Für Windows oder
CUDA muss derselbe Test auf dem betreffenden Gerät ausgeführt werden.
