# Eigener skalierbarer Modellkern – 0.11

Der bisherige 33.571-Parameter-Kern bleibt als Desktop-/Laborreferenz erhalten. `ugin.modelcore` ist ein zusätzlicher, größer trainierbarer Nachfolgekern: eigene Architekturimplementierung und zufällige Anfangsgewichte, mit PyTorch als Rechenbibliothek. Es werden keine Fremdgewichte oder Modell-APIs geladen. PyTorch und die übrigen Bibliotheken bleiben Software ihrer jeweiligen Rechteinhaber; deren Lizenzen werden dadurch nicht zu UGIN-eigenen Lizenzen.

## Was ausgeführt werden kann

- Kausaler Decoder mit Rotary-Positionen, RMSNorm, SwiGLU, geteilten Ein-/Ausgabegewichten und effizienter Attention.
- Breite, Tiefe, Köpfe, Kontext und Zwischenbreite über JSON; keine Obergrenze aus dem alten Laptopmodell. Unpassende Kopfbreiten werden abgelehnt. Kontextangaben sind **UTF-8-Bytes**, nicht Wörter.
- CPU/float32 oder CUDA/float32; bfloat16 nur auf einem geeigneten CUDA-Gerät. Aktivierungs-Checkpointing und korrekt nach tatsächlichen Zielbytes gewichtete Gradientenakkumulation.
- AdamW, Warmup, Gradient-Clipping, Abbruch bei nichtendlichen Werten. Die Lernrate bleibt nach dem Warmup konstant; kein automatisches Hyperparameterverfahren.
- Fortsetzung mit Gewichten, Optimierer, Schrittzahl und Zufallszuständen. Datensatz und Trainingseinstellungen müssen übereinstimmen. Jeder Fortsetzungszweig bekommt einen neuen Ausgabeordner. Checkpoints werden nicht überschrieben.
- Explizites Wachstum um zusätzliche Schichten und/oder Kontext. Neue Restzweige starten mit Nullausgabe, wodurch die bisherigen Ausgaben erhalten bleiben. Das beweist keine Fähigkeit auf längeren Eingaben. Wachstum beginnt einen neuen Versuch mit zurückgesetztem Optimierer.
- Getrennte Trainings-, Validierungs- und versiegelte Aufgabenfamilien. Validierung zeigt auch Fachwerte. Explizite Auswertung erzeugt eine Fehlerliste mit tatsächlichen generierten Antworten und Checkpoint-Fingerabdruck.

Das ist ein trainierbarer Forschungskern, kein bereits kompetentes Sprachmodell. Das Standardtraining verändert keine Sicherheitsdienste, lädt nichts aus dem Internet und führt keinen generierten Modelltext aus. Es ist ein vom Besitzer gestartetes Forschungsprogramm außerhalb des laufenden SÜU-gesteuerten Desktop-Trainings; dessen Temperatur- und Rechteprüfungen sind hier **nicht automatisch angeschlossen**. Keine automatische Übernahme in das Hauptmodell und keine Erweiterung der Selbständerungsrechte.

## Installation

Aus dem Programmordner, in einer eigenen Python-Umgebung mit passendem PyTorch für den Trainingsrechner:

```bash
python -m pip install '.[training]'
python -m ugin.modeltrain inspect --config config/model/research.json
```

Die geprüfte Umgebung verwendet Python 3.12, PyTorch 2.14.1+cpu und NumPy 1.26.4. CUDA und Windows wurden hier nicht ausgeführt. GPU-Kompatibilität muss mit der tatsächlich installierten PyTorch-/Treiberkombination geprüft werden; eine funktionierende Windows-Grafikausgabe belegt sie nicht.

Konfigurationen: `smoke.json` für Funktionstests, `research.json` für einen größeren Versuch, `large.json` für einen deutlich größeren Trainingsrechner. `inspect` berechnet die Parameterzahl, ohne die Gewichte anzulegen. Die angezeigten Gewichtsbytes sind **kein vollständiger Trainingsspeicherbedarf**. Die Konfigurationen sind Ausgangspunkte, keine nachgewiesenen optimalen Modelle.

## Daten

Eine JSON-Zeile enthält genau `domain`, `question`, `answer`, `family`, `provenance`, `license` als Strings. Beispiel:

```json
{"domain":"Mathematik","question":"Was ist 12+3?","answer":"15","family":"addition-zweistellig-einstellig","provenance":"Eigener geprüfter Aufgabengenerator","license":"Eigene Aufgaben, lokal freigegeben"}
```

Für Textvortraining ist `question` die leere Zeichenkette und `answer` der vollständige Textabschnitt. Dann werden alle Textbytes vorhergesagt. Bei Frage/Antwort-Aufgaben trägt nur die Antwort einschließlich Endzeichen zum Lernziel bei. Fächer verwenden gemeinsame Gewichte; neue Fachnamen benötigen kein neues Netz.

Zusammengehörige Aufgaben, Dokumentabschnitte und Varianten müssen dieselbe Familie erhalten. Die Familie bestimmt dauerhaft den Split (60/20/20 nach Hash), kompatibel zum bisherigen Korpus. Exakte normalisierte Duplikate und gleiche Fragen in unterschiedlichen Familien werden abgewiesen. Semantische Duplikate erkennt dieses Verfahren nicht automatisch. Datensätze werden auf der Festplatte in SQLite indiziert; sie müssen nicht vollständig im RAM liegen. Zu lange Beispiele werden abgewiesen, nicht still abgeschnitten. Herkunft und Lizenzangabe sind Deklarationen des Datenlieferanten, keine automatische rechtliche oder sachliche Verifikation und keine USD-Freigabe.

```bash
python -m ugin.portable --home ./UGINDATA
python -m ugin.modeltrain prepare --source config/model/demo.jsonl --output UGINDATA/datasets/demo.sqlite --context 128
python -m ugin.modeltrain train --config config/model/smoke.json --data UGINDATA/datasets/demo.sqlite --output UGINDATA/runs/test-1 --steps 20 --batch 2 --accumulate 2 --eval-every 10
```

Die Demo besteht aus 120 synthetischen Additionsaufgaben und dient nur zum Prüfen der Technik. Sie ist kein ausreichender Sprach-/Forschungskorpus und kein Generalisierungsnachweis. Eigene größere Datensätze müssen kuratiert werden. Inhaltlich bereits bekannte Prüffamilien nicht später als Trainingsfamilien umbenennen.

## Fortsetzen, auswerten, generieren und wachsen

```bash
python -m ugin.modeltrain train --resume UGINDATA/runs/test-1/step-000000020.pt --data UGINDATA/datasets/demo.sqlite --output UGINDATA/runs/test-2 --steps 40 --batch 2 --accumulate 2 --eval-every 10
python -m ugin.modeltrain evaluate --checkpoint UGINDATA/runs/test-2/step-000000040.pt --data UGINDATA/datasets/demo.sqlite --split validation --output UGINDATA/reports/validation.json
python -m ugin.modeltrain generate --checkpoint UGINDATA/runs/test-2/step-000000040.pt --question 'Was ist 12+1?' --domain Mathematik
python -m ugin.modeltrain grow --checkpoint UGINDATA/runs/test-2/step-000000040.pt --layers 2 --context 256 --output UGINDATA/models/grown.pt
```

Nach Wachstum die ausgegebene Modellkonfiguration als JSON speichern und `train --initialize UGINDATA/models/grown.pt --config ...` verwenden. `--initialize` übernimmt nur passende Gewichte und startet Optimierer/Zähler neu; `--resume` setzt den bisherigen Trainingslauf fort. `--steps` ist die gewünschte Gesamtzahl, nicht die Zahl zusätzlich anzuhängender Updates. Für GPU-Training `--device cuda`, bei geeigneter Hardware optional `--precision bfloat16`.

`evaluate --split sealed` ist nur für einen abschließenden Audit vorgesehen; das Trainingsprogramm liest diesen Split nicht. Der Nutzer kann ihn dennoch bewusst auswerten, also ist dies keine kryptographische Geheimhaltung. Wiederholte Tests und Entscheidungen danach verbrauchen die Unabhängigkeit dieses Testsatzes. Berichte enthalten höchstens `--limit` gleichmäßig ausgewählte Beispiele (Standard 128) und nennen auch die Gesamtzahl.

Die Fehlerliste wird nicht automatisch zu Lehrdaten: Versiegelte/Validierungsaufgaben bleiben außerhalb des Trainings. Für neue Übungsdaten müssen eigenständige Trainingsfamilien und überprüfte Referenzen erstellt werden.

## Noch offen

Der neue Checkpointtyp lässt sich per CLI trainieren und verwenden. Seit 0.12 kann ein separat geprüfter Kandidat als zusätzlicher Chatkern aktiviert werden; siehe [Modellübernahme](MODELLUEBERNAHME-012.md). Die vollständige Verbindung mit den alten Gedächtnis- und Weltlaborverfahren bleibt ein eigener Integrationsschritt. Es gibt noch kein synchronisiertes Multi-GPU-Training, keine automatische Gewichtsvereinigung von Workern, keine multimodale Architektur und keine allgemeine autonome Forschung. Größere Kontexte bedeuten nicht automatisch bessere Langzeitplanung. Die Bytekodierung ist einfach und sprachunabhängig, aber bei langen Texten ineffizienter als ein geeigneter gelernter Tokenizer.

Die Architektur verwendet bekannte veröffentlichte Verfahren; sie wird nicht als neu entdeckter Lernalgorithmus dargestellt. Technische Referenzen: [PyTorch Attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention), [Checkpointzustände und Fortsetzung](https://docs.pytorch.org/tutorials/beginner/saving_loading_models), [eingeschränktes Laden von Checkpoints](https://docs.pytorch.org/docs/stable/notes/serialization.html). Fremde Checkpoints trotzdem nur als untrusted Kandidaten behandeln; `weights_only=True` garantiert weder sachliche Zuverlässigkeit noch Immunität gegen Speicherüberlastung.
