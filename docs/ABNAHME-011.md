# Prüfstand 0.11.0

## Ergebnis

**258 Tests bestanden, keine übersprungenen Tests**, Laufzeit 260,536 Sekunden. Darunter 13 neue Tests zum skalierbaren Modellkern, Training und Rechnernetz. [Vollständiges Protokoll](reports/v011/all-tests.log).

Geprüft sind Kausalität, Parameterzählung, Gradienten, identische Gradienten mit Aktivierungs-Checkpointing, korrekt gewichtete Akkumulation bei unterschiedlichen Antwortlängen, Antwortmaskierung und reines Textvortraining, Familienaufteilung, Ablehnung von Duplikaten/Überlängen und ein echter Lernschrittvergleich. Ein kleines Testmodell reduziert den Trainingsverlust nach 30 Updates auf weniger als die Hälfte; das ist ein Überanpassungs-/Funktionsnachweis auf zwei bekannten Beispielen, kein Generalisierungserfolg.

Eine durchgängige CPU-Folge mit vier Updates und eine Folge mit Speichern nach zwei Updates und anschließender Fortsetzung ergeben **bitweise identische Gewichte**. Geänderte Datensätze verhindern die Fortsetzung. Neue Schichten mit anfangs neutralen Restzweigen bewahren im Test die bisherigen Logits exakt. Daraus folgt keine bereits erworbene Nutzung zusätzlicher Kapazität.

## Netzwerk und Portabilität

Ein echter lokaler HTTP-Auftrag wurde authentifiziert vom Hauptprozess verteilt, in einem separaten Worker-Unterprozess trainiert und als Checkpoint zurückgegeben. Der Hauptzustand wurde nicht zum neuen Modell umgestellt. TLS wurde mit einem temporären Testzertifikat getestet: unbekannte Zertifikate werden abgewiesen, mit explizitem Vertrauensanker funktioniert der Abruf. Falsche Token, falsche/abgelaufene Zuweisungen und zu große Resultate werden abgelehnt. Widerruf und abgebrochene Aufträge sperren weitere Zugriffe. Die Warteschlange und der kopierte Datensatz funktionieren nach Verschieben in einen anderen Hauptordner weiter.

Die Netzwerkprüfungen liefen ausschließlich über Loopback auf einem Linux-Rechner. Kein externer Rechner, Router, öffentliches Internet, Windows oder GPU wurde damit praktisch abgenommen. Der Koordinator wurde nicht als permanenter Dienst eingerichtet. TLS-Zertifikate und Testzugänge aus den Tests werden nicht mitgeliefert. Die 32-Verbindungsgrenze und Worker-Zeitbegrenzung sind implementiert; ein öffentlicher Last-/Angriffstest ist nicht Bestandteil dieser Abnahme.

## Zusätzlicher CLI-Probelauf

Die mitgelieferte Demo wurde in 85 Trainings-, 15 Validierungs- und 20 versiegelte Beispiele aufgeteilt. Ein separates kleines Modell erhielt 20 echte Updates. Validierungs-NLL nach diesen Updates: **5,542063**. Die anschließende freie Generierung löste **0 von 15** Validierungsaufgaben exakt. Das belegt ausführbares Training, noch keine brauchbare Rechenfähigkeit. [Trainingsprotokoll](reports/v011/demo-training.log) und [explizite Generationsauswertung samt Fehlerliste](reports/v011/demo-evaluation.json). Der versiegelte Split wurde in diesem Probelauf nicht ausgewertet.

Die große Konfiguration wurde nur rechnerisch inspiziert: 736.573.440 Parameter; die Research-Konfiguration 27.404.288. Große Gewichte wurden weder angelegt noch trainiert. Die vorhandenen Liefergewichte des bisherigen Desktopmodells sind unverändert.

## Statische Prüfungen und Schutzrahmen

Ruff E4/E7/E9/F/I für alle UGIN-Module bestanden; die fünf neuen Module bestehen mypy mit `check-untyped-defs`, übersprungenen Importanalysen und ignorierten fehlenden Fremd-Stubs. Das ist keine vollständige Typprüfung von PyTorch. Python-3.10-Syntax und Shellsyntax sind geprüft. [Ruff](reports/v011/ruff.log), [mypy](reports/v011/mypy-new-final.log).

Alle **14 geschützten Dateien** der v08-Basis sind unverändert, ebenso der Seed-SHA256 `d9e352e602710ab4bc610fccfa6c0310327d92c3d9d71a92684591fb92e1b55b`. [Hashprüfung](reports/v011/protected.json). Systempfade und Paketversion wurden auf 0.11 aktualisiert; keine Systeminstallation wurde ausgeführt.

Bandit meldet in den neuen Modulen drei Stellen: Import von subprocess, fester Python-Trainingsaufruf ohne Shell und ein bewusst abgefangener Fehler beim Melden eines bereits gescheiterten Workers. Letzterer verschluckt nicht den ursprünglichen Fehler: dieser wird erneut ausgelöst; ungültige Zuweisungen dürfen keinen späteren Auftrag ändern. Der Prozessaufruf nimmt keine Remote-Befehlszeichenkette entgegen. [Rohbefund](reports/v011/bandit-new.json). Das ist eine manuelle Einordnung, kein Nachweis vollständiger Netzwerksicherheit.

Das entpackte Paket wurde installiert; seine Dateiprüfsummen wurden geprüft. Ein Chat-Aufruf mit `UGIN_HOME` erzeugte den Zustand im vorgegebenen portablen Ordner. [Paketprüfung](reports/v011/package-check.json).

## Offene Integrationen

Der neue Modellkern ist per CLI trainier- und nutzbar, aber nicht als Backend des bisherigen Desktop-/Weltlaborverbunds angeschlossen. Netzwerk-Resultate sind untrusted Kandidaten; Übernahmeprüfung, Selbstschutzanalyse großer Checkpoints und autonome USD-gebundene Auftragsvergabe fehlen noch. Der Besitzer startet die Forschungsprogramme explizit. Die bisherigen SÜU-/USD-Sicherheitsdienste überwachen diese getrennten Programme nicht automatisch. Produktive OS-Trennung ist weiterhin nicht auf dem Zielrechner installiert oder geprüft.

Kein synchrones verteiltes Multi-GPU-Training, kein automatisches Zusammenführen unabhängig trainierter Gewichte und keine garantierte allgemeine oder übermenschliche Intelligenz. [Modellanleitung](MODELL-011.md) und [Netzwerkanleitung](RECHNERNETZ-011.md) beschreiben Grenzen und Betrieb. [Vorheriger Stand 0.10](ABNAHME-v010.md).
