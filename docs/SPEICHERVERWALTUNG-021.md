# Dynamisches RAM-/VRAM-Management 0.21 (P1.2)

Umsetzung der Anforderung vom 25.10.2026: nur aktuell benötigte Modelle,
Module und Daten bleiben geladen; Unbenutztes wird entladen und bei Bedarf
automatisch wieder geladen, ohne Lernzustände zu verlieren.

## Bausteine (`ugin/memorymanager.py`)

- **ComponentManager** – Register mit `loader`, optionalem `saver`, Schätzung
  und `unloader`. `use(name, modify=…)` lädt bei Bedarf und **pinnt** für die
  Dauer einer Operation (laufendes Update, Prüfung). Gepinnte Komponenten werden
  nie entladen; passt eine neue Komponente nicht neben die gepinnten, folgt
  `MemoryBudgetError` statt Budgetüberschreitung. Sonst LRU-Verdrängung.
- **Budget** – RAM höchstens 50 % des Rechners (Standard 25 %), VRAM höchstens
  die vorhandene 85-%-Allocatorgrenze. Höhere Werte werden abgewiesen; keine
  bestehende Grenze wurde verändert.
- **Verlustfreies Entladen** – eine veränderte (`dirty`) Komponente wird zuerst
  atomar gesichert. Scheitert die Sicherung, bleibt sie geladen und `dirty`.
  Ohne `saver` wird ungesicherter Zustand nie verworfen. Bricht eine
  verändernde Operation (`use(modify=True)`) mit einem Fehler ab, wird der
  halb veränderte Zustand **nicht** gesichert, sondern verworfen
  (`discard_after_error`, mit Kennzeichen für verlorene ungesicherte
  Änderungen); der nächste Zugriff lädt den letzten gesicherten, konsistenten
  Stand.
- **Ehrliche Freigabe** – nach dem Fallenlassen prüft eine schwache Referenz,
  ob das Objekt wirklich frei ist (`released` im Journal). Hält ein Aufrufer
  noch eine Referenz, wird das gemeldet statt behauptet. RSS wird nach
  `gc.collect()` und `malloc_trim` aus `/proc/self/statm` gemessen; auf CUDA
  `synchronize()` + `memory_allocated` (nicht nur `empty_cache`).
- **TrainingSession** – Modell + AdamW + Sampler-RNG + eigener Torch-RNG +
  Schritt. Sicherung über das bestehende Checkpointformat
  (`modeltrain.save_checkpoint`, unveränderliche `step-N.pt`, Abstammung) und
  einen atomaren Zeiger `latest.json`. Das Update entspricht der Regel von
  `modeltrain.train` (AdamW, Warmup, Clipping, Tokennormierung). Durch den
  eigenen RNG pro Sitzung (CPU und, auf CUDA, der Geräte-RNG) ist
  abwechselndes Training mehrerer Modelle in einem Prozess bitgleich zum
  ununterbrochenen Einzellauf. Vor jedem Update wartet die Sitzung per
  `ThermalGuard.hold`, solange 90 °C erreicht sind, bis ≤ 75 °C.
- **Semantischer Index** – `SemanticMemory.unload_index()` verwirft nur den
  abgeleiteten SVD-Index; Notizen bleiben in SQLite. Die Desktop-App
  registriert ihn und entlädt ihn nach 300 s Leerlauf (`status`), sowie auf
  `memory.release`; `memory.status` zeigt den Zustand.
- Daten bleiben diskbasiert (SQLite `Dataset`); eine Sitzung öffnet ihren
  Datensatz erst beim Training und schließt ihn beim Entladen.

## Gemessene Abnahme (`python -m ugin.memorymanager demo`)

Beleg: `work/v021/memory-demo/report.json`, Journal `journal.jsonl`,
`/usr/bin/time`-Ausgabe `work/v021/memory-demo.time`. CPU, 1 Thread, 3 Zyklen,
je 4 Updates; Budget 59,6 MB (fasst die Transformer-Sitzung, nicht beide).

| Messgröße | Ergebnis |
| --- | --- |
| Konfigurationen | Transformer 3,48 M Parameter / Mathematik-Daten; Graph (2×GRU) / Logik-Daten |
| gleichzeitig geladen | während der Trainingswechsel nie beide (`never_both_resident: true`); bei der abschließenden Fortsetzungsprüfung kurz beide, innerhalb des Budgets |
| Laden/Entladen | je 5 Ladevorgänge und 5 Entladungen pro Konfiguration, alle 10 `released: true` |
| RSS beim Verdrängen des Transformers | −46,2 / −47,7 / −47,7 MB bei −47,8 MB verwalteten Tensorbytes |
| Ergebnisse nach Wiederladen | Logits und Validierungs-NLL bitgleich |
| Fortsetzung vs. ununterbrochene Referenz | Gewichte, AdamW-Momente, Schritt und Sampler-RNG bitgleich (beide) |
| kalte Ladezeit (letzter Messlauf) | erster Transformer 3,41 s (inkl. Importen), danach 0,33–0,44 s; Graph 0,05–0,17 s |
| Spitzen-RSS des ganzen Laufs | ≈ 440 MiB (450.764 KiB laut `/usr/bin/time`) inkl. Torch-Import und Referenzläufen |

## Tests (`tests/test_memorymanager021.py`)

Budgetgrenzen, LRU/Pinning/`MemoryBudgetError`, gepinnte Komponente nicht
entladbar, gescheiterte Sicherung behält Zustand, ungesicherter Zustand ohne
Saver wird nicht verworfen, gemessene RSS-Abnahme (320-MB-Array), gemeldete
festgehaltene Referenz, semantischer Index, Demo-Abnahme, **SIGKILL** eines
trainierenden Kindprozesses mit exakter Fortsetzung ab dem letzten gesicherten
Schritt, abgebrochenes Checkpointschreiben (vorheriger Stand bleibt gültig, keine
`.tmp`-Reste), Verwerfen nach Fehler; CUDA-Abnahme der Demo (nur mit GPU,
`CudaTrainingSessionTests`). Temperaturwarten: `tests/test_thermal021.py`.

## Grenzen

- VRAM auf der GTX 950M gemessen (`work/v021/gpu/memory-demo-2/report.json`,
  deterministische Kernels): je Verdrängung −47.765.504 B `memory_allocated`
  bei −47.769.600 B verwalteten Tensoren, Wiederladen und Fortsetzung
  bitgleich, nach dem Entladen aller Komponenten 0 B (cuBLAS-Arbeitsbereiche
  werden mit der letzten CUDA-Komponente freigegeben). Ohne deterministische
  Kernels ist Bitgleichheit auf CUDA nicht zugesichert. Nur eine GPU geprüft.
- Häufige Wechsel schreiben je einen unveränderlichen Checkpoint (Thrashing
  kostet Plattenplatz und 0,33–0,44 s kalte Ladezeit je Neuladen von 3,5 M Parametern).
  Checkpoints werden nach Datenpolitik nicht automatisch gelöscht.
- Der ältere NumPy-Textlerner der Desktop-App bleibt geladen, weil sein
  Thread das Modell besitzt (Textseed ≈ 0,34 MB komprimiert). Seit Phase 5 ist
  er als dauerhaft geladene Komponente `text-learner` im Speicherverwalter
  eingetragen (`register_resident`): Seine Gewichte und Adam-Momente werden
  exakt mitgezählt, nach Modellwechseln neu gemessen und in der Statusanzeige
  ausgewiesen. Andere Komponenten bekommen nur den Rest des Budgets. Er wird
  nie entladen. Ein Auslagern brächte wegen der Größe praktisch nichts und
  würde den Lern-Thread gefährden (`tests/test_memorymanager021.py`,
  `test_resident_text_model_is_counted_and_never_unloaded`).
  Trainer, Bewertung und moderne Inferenz laufen ohnehin in eigenen, danach
  beendeten Prozessen.
- Das Budget zählt die Tensoren der verwalteten Komponenten exakt; Python-
  Objekte, Allocator-Fragmentierung und fremde Prozesse zählt es nicht. Die
  prozessweite 50-%-Grenze des Trainingsdienstes bleibt maßgeblich.
