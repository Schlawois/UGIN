# Portabler Worker-Funktionstest

Der neue Befehl führt auf dem jeweiligen Rechner den echten festen
Trainingsweg aus `ugin.modelnet.work_once` aus. Ein lokaler Dateitransport
liefert den kleinen Prüfauftrag und nimmt das Ergebnis entgegen. Es gibt
keinen Listener, keine Registrierung, keine Zugangsdaten und keine
Internetübertragung.

Der Test erstellt eigene synthetische Daten, trainiert ein kleines Modell,
lädt den Checkpoint auf der CPU wieder und führt anschließend über
`ugin.modeltrain` einen weiteren Optimierungsschritt mit dem gespeicherten
Optimierer aus. Er prüft endliche Gewichte, tatsächlich veränderte Gewichte,
Schrittzähler und die Datenprüfsumme. Er aktiviert kein Hauptmodell und
belegt keine inhaltliche Modellqualität.

## Linux

Im Projektordner mit der eingerichteten Python-Trainingsumgebung:

```bash
python -m ugin.workercheck --output ./abnahme-cpu --device cpu
python -m ugin.workercheck --output ./abnahme-cuda --device cuda
```

Jeder Aufruf benötigt einen **neuen** Ausgabeordner. Alle Checkpoints,
Protokolle und der maschinenlesbare Abschlussbericht `report.json` bleiben
in diesem Ordner. Die Python-Umgebung muss bereits die optionale
Trainingsabhängigkeit PyTorch enthalten. Der Test installiert nichts.

## Windows

Der Python-Test besitzt denselben Aufruf unter Windows. Beispielsweise mit
der bereits eingerichteten Umgebung des Windows-Workers:

```powershell
& .\.venv-worker\Scripts\python.exe -m ugin.workercheck --output .\abnahme-cpu --device cpu
& .\.venv-worker\Scripts\python.exe -m ugin.workercheck --output .\abnahme-cuda --device cuda
```

Der bestehende Einstieg `windows-worker.ps1` ist für registrierte
Netzwerkaufträge gedacht; für diese lokale Prüfung wird er nicht benötigt.
Die Befehle werden als Argumentlisten ohne Shell ausgeführt. Pfade mit
Leerzeichen werden unterstützt. Für den Abbruch des Prozessbaums bei
Zeitüberschreitung verwendet Windows sein Werkzeug `taskkill /T /F`.
Eine fehlgeschlagene Bereinigung wird ausdrücklich im Bericht vermerkt.

**Die Bereitstellung dieses Befehls ist noch keine praktische Abnahme auf
Windows.** Ein Windows-Nachweis entsteht erst durch einen erfolgreichen
Lauf auf einem Windows-Rechner.

## Grenzen und Ergebnis

Standardmäßig werden zwei Trainingsschritte plus ein Fortsetzungsschritt
mit einem Zeitbudget von 180 Sekunden ausgeführt. `--steps` erlaubt 1 bis
10 initiale Schritte; `--max-seconds` 10 bis 600 Sekunden. Das Budget umfasst
auch den Import von PyTorch. Beim Timeout wird die Prozessgruppe bzw. unter
Windows der Prozessbaum beendet; zur Bereinigung können einige Sekunden
hinzukommen. Dieser Funktionstest ist kein Last- oder Dauertest.

| Status | Bedeutung | Exitcode |
| --- | --- | --- |
| `passed` | Training, CPU-Wiederladen und ein Fortsetzungsschritt bestanden | 0 |
| `failed` | Ausführung, Prüfung oder Zeitbudget fehlgeschlagen | 1 |
| `not_tested` | Angeforderte CUDA-Ausführung in dieser Python-Umgebung nicht verfügbar | 2 |

Fehlende Trainingsabhängigkeiten führen zu `failed` mit Fehlerbeschreibung.
Der Bericht enthält Betriebssystem, Python, ausführbare Python-Datei,
PyTorch-Version, CUDA-Build und gegebenenfalls GPU-Name, Rechenarchitektur
und Speichergröße. Er beschreibt nur die Sicht der aktuellen
Ausführungsumgebung.

Netzwerkübertragung, USD-Freigabe, mehrere physische Rechner, produktive
Dienste und Modellqualität bleiben in diesem Bericht **`not_tested`**.
Für eine vollständige Geräteabnahme sind zusätzlich die getrennte
USD-/Netzwerkprüfung und ein tatsächlicher Auftrag zwischen den Geräten
erforderlich. Ein erfolgreicher CPU-Test ersetzt keinen CUDA-Test.
