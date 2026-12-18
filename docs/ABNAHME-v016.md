# Prüfstand 0.16.0

## Umfang

Weiterentwicklung des strukturierten Gedächtnisses, Anbindung abgeschlossener Laborprüfungen und praktische Geräteprüfung auf dem verfügbaren Linux-PC. Dies ist keine Abnahme der gesamten Forschungsvision. Die [Anforderungsmatrix](AUSBAU-016.md) benennt die offenen Teile ausdrücklich.

## Nachweise

**291 Tests bestanden, keiner übersprungen**, Laufzeit 185.554 Sekunden. Zusätzlich bestanden die sieben gezielten Abschlussprüfungen in 8.377 Sekunden.

Der Gesamtlauf steht in [all-tests.log](reports/v016/all-tests.log); gezielte Tests des abschließenden Chat-Konflikthinweises und der Wiederaufnahme der Lernschleife stehen in [targeted-final.log](reports/v016/targeted-final.log). Die Laborgedächtnisprüfung verwendet kontrollierte Prüfberichte und belegt Persistenz und Wiederanlauf, keine eigenständige wissenschaftliche Entdeckung. Der Gesamtlauf enthält zusätzlich einen tatsächlichen lokalen Trainings-/Weltprüfungs-/Ablehnungsdurchlauf.

[Gerätebericht](reports/v016/device-report-final.json): Der tatsächliche CPU-Optimierungsschritt besteht mit endlichen, veränderten Gewichten. PyTorch ist 2.14.1+cpu, CUDA ist nicht verfügbar. `nvidia-settings` 510.47.03 ist installiert; `/proc/driver/nvidia/version` meldet ein geladenes Kernelmodul 580.178.04. Die Settings-Abfrage liefert dieselbe Treiberversion und gleichzeitig Fehlermeldungen. `nvidia-smi` scheitert; die NVIDIA-Gerätedateien sind in dieser Ausführungsumgebung nicht sichtbar. Diese Beobachtungen beweisen weder einen defekten Desktop-Treiber noch funktionierendes CUDA-Training. Es wurden keine Treiber installiert oder verändert.

Windows, mehrere physische Rechner, GPU-Training und die produktive Systemdienstinstallation wurden nicht abgenommen. Es stand nur dieser Linux-PC zur Verfügung.

## Statische Prüfung und Schutzgrenze

Die [14 geschützten Dateien](reports/v016/protected.json) sind gegenüber dem festgeschriebenen Stand unverändert. Ruff besteht für alle in diesem Ausbau geänderten Python-Module und Tests mit E4/E7/E9/F/I. Mypy besteht für die drei neuen Module mit `--check-untyped-defs --ignore-missing-imports --follow-imports=skip`. Das ist keine vollständige Typprüfung sämtlicher Abhängigkeiten.

Bandit meldet zwei Hinweise niedriger Schwere im Geräteprüfer: Import und Aufruf von `subprocess` (B404/B603). Geprüft: Der CLI-Pfad verwendet feste lokale Diagnosebefehle, Argumentlisten ohne Shell und ein Zeitlimit; die CLI nimmt keine auszuführenden Befehle entgegen. Die Hinweise sind im [vollständigen Bericht](reports/v016/bandit.json) erhalten. Eine umfassende unabhängige Sicherheitsprüfung wird damit nicht behauptet.

Die im Netzwerktest erwartete Ablehnung fremder TLS-Zertifikate kann SSL-Fehlermeldungen im Protokoll erzeugen; maßgeblich ist das abschließende Testresultat.

[Vorheriger Prüfstand 0.15.0](ABNAHME-v015.md).
