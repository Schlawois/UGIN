# Prüfstand 0.18.0

**300 Tests bestanden, keiner übersprungen**, Laufzeit 233.514 Sekunden. [Vollständiges Protokoll](reports/v018/all-tests.log). Der Gesamtlauf verwendet die bestehende CPU-Trainingsumgebung (PyTorch 2.14.1+cpu).

## Durchgängiger verteilter Laborweg

Ein Integrationstest führt zwei echte Trainingsrunden über den lokalen HTTP-Worker aus: erzeugte Weltdaten, USD-Antrag, Freigabe, begrenztes Workertraining, Rückgabe, Prüfsummenabgleich, unabhängige Sandbox-Modellprüfung und Weltmessungen. Die zweite Runde übernimmt das geprüfte Tensor-Bundle der ersten Runde und weist die vollständige Trainingshistorie nach. Beide sehr kurzen Testmodelle bestehen die Leistungsfreigabe nicht; das Hauptmodell bleibt unverändert.

Die Admin-Freigabe wird ausschließlich für diese Testanträge durch den Testcode ausgeführt. Die SÜU-Gesundheitsantwort ist dabei kontrolliert ersetzt. Dies ist keine produktive Betriebssystemrechte-Abnahme. Zusätzliche Tests prüfen Ablehnung ohne Ersatzantrag, fehlenden lokalen Ausweichweg und manipulierte Ergebnisse vor Beginn der Modellprüfung.

## GPU-Befund korrigiert

Außerhalb der normalen Sandbox erkennen `nvidia-smi` und NVIDIA Settings die GTX 950M mit Treiber 580.178.04. Die vorhandene CPU-PyTorch-Umgebung wurde nicht verändert. Eine separate CUDA-Umgebung wurde im Arbeitsordner eingerichtet.

[Positiver Geräte-/Trainingstest](reports/v018/gpu-device-report.json): PyTorch 2.6.0+cu124, CUDA 12.4, Compute Capability 5.0. Ein tatsächlicher UGIN-Optimierungsschritt auf CUDA verändert Gewichte; alle geprüften Werte sind endlich.

[GPU-Trainerprotokoll](reports/v018/gpu-training.log): Das vorhandene kleine Modell aus `config/model/smoke.json` durchläuft fünf echte Schritte, Validierung und Checkpoint-Speicherung. Das ist ein Funktionsnachweis, keine Messung allgemeiner Intelligenz, kein Langzeittest und keine Abnahme großer Modellkonfigurationen.

Der [Sandbox-Gerätebericht](reports/v018/device-report.json) zeigt weiterhin fehlenden Gerätezugriff und CPU-PyTorch. Diese Ausführungsumgebungen dürfen nicht verwechselt werden.

Ein weiterer GPU-Aufruf setzt denselben Stand mit geladenem Optimierer- und CUDA-Zufallszustand bis Schritt sechs fort. [Fortsetzungsprotokoll](reports/v018/gpu-resume.log), [CPU-Leseprüfung der GPU-Checkpoints](reports/v018/gpu-checkpoint-check.json), [lokal installierte CUDA-Umgebungspakete](reports/v018/gpu-requirements.txt).

## Statische Prüfung und offene Abnahme

Ruff und Mypy bestehen für die geänderte Lernschleife und ihre neue Dispatch-Anbindung. Der Geräteprüfer wurde zusätzlich statisch und durch den echten Geräteaufruf geprüft. Die [14 geschützten Dateien](reports/v018/protected.json) sind unverändert.

Windows, mehrere physische PCs und der produktive Dienstverbund mit getrennten OS-Konten wurden nicht abgenommen. Das aktuelle Netzwerktestergebnis stammt von einem Linux-PC. Freie Forschungsgebiete, verlässlich selbst entwickelte Prüfverfahren und beliebige neue Modellarchitekturen bleiben offen; eine Anforderungsmatrix und die genaue Bedienung stehen in [VERTEILTE-LERNSCHLEIFE-018.md](VERTEILTE-LERNSCHLEIFE-018.md).

Der erwartete TLS-Negativtest kann SSL-Fehlermeldungen im ansonsten bestandenen Testprotokoll ausgeben. Maßgeblich ist das abschließende Ergebnis. [Vorheriger Prüfstand](ABNAHME-v016.md).
