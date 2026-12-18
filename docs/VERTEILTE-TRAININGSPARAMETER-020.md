# Unveränderliche Einstellungen verteilter Trainingsrunden

Die Wahl von Lernrate, Fachbereich und Zufallsstart wird über die gesamte
Auftragskette transportiert: lokale Lernplanung → vorbereiteter Auftrag →
USD-Anzeige und Einmalfreigabe → Warteschlange → festes Workerprogramm →
Checkpoint → unabhängige Modellprüfung. Ein Worker-Ergebnis bleibt zunächst
in Quarantäne. Diese Erweiterung aktiviert kein Hauptmodell.

## API

`dispatch_service.stage(...)` und `dispatch_round.prepare(...)` akzeptieren die
optionalen Schlüsselwortargumente `batch=2`, `accumulate=1` und
`training_settings=None`. `modelnet.Queue.submit(...)` akzeptiert ebenfalls
`training_settings`. Wenn dieses Argument gesetzt ist, enthält es genau:

```json
{"lr":0.0003,"focus_domain":null,"seed":271,"warmup":100,"precision":"float32"}
```

Die Lernrate muss endlich, positiv und höchstens 0,01 sein. Seed liegt zwischen
0 und 2³¹−1, Warmup zwischen 0 und 1.000.000. `focus_domain` ist entweder `null`
oder ein nichtleerer Fachbereichsname mit höchstens 100 UTF-8-Bytes und ohne
Steuerzeichen. Unterstützte Präzisionen sind `float32` und `bfloat16`; letztere
setzt weiterhin eine dafür geeignete CUDA-GPU voraus. Batch ist auf 1–64 und
Gradientenakkumulation auf 1–1024 begrenzt.

Die CLI-Befehle `dispatch_service stage`, `dispatch_round prepare` und
`modelnet submit` nehmen die fünf Werte über `--training-settings DATEI.json`
entgegen. `DistributedTraining` übernimmt sie direkt aus den Argumenten der
lokalen Trainingsrunde. Fehlen einzelne dieser fünf CLI-Argumente, gelten die
gleichen Standardwerte wie im festen Trainer. Ein nachträglicher Wechsel der
Parameter eines bereits vorbereiteten Auftrags wird abgewiesen.

Der USD zeigt die tatsächlichen Einstellungen einschließlich Batch und
Akkumulation an. Die Genehmigung bindet sie zusammen mit Empfänger, Daten und
optionalem Initialmodell. Die Warteschlange lehnt Einstellungen ab, die von
dieser Freigabe abweichen. Der Worker übergibt jeden gesetzten Wert ausdrücklich
an den festen Trainer; diese Daten sind keine ausführbaren Befehle.

## Unabhängige Ergebnisbindung

Der Besitzer beziehungsweise Koordinator ruft auf:

```python
from ugin.trainsettings import checkpoint_settings

expected = checkpoint_settings(settings, batch=1, accumulate=2)
registry.assess(
    candidate, training, audit,
    baseline=baseline,
    expected_config=config,
    expected_steps=steps,
    expected_settings=expected,
    initializer_bundle=initializer,
)
```

Die feste isolierte Prüfung vergleicht die vollständigen Checkpoint-Einstellungen
mit diesen unabhängig gelieferten Sollwerten. Der Koordinator prüft die
zurückgemeldeten Werte erneut. `modeldeploy assess --expected-settings DATEI.json`
erlaubt denselben Weg in der CLI. Die Datei enthält den vollständigen Block aus
`checkpoint_settings`, einschließlich `batch` und `accumulate`; bei fehlendem
Fachbereich wird `focus_domain` ausgelassen.

Alte Aufträge ohne `training_settings` behalten ihr bisheriges Manifest und
Warteschlangenschema. Der neue Parameterblock ist optional; die unabhängige
Bindung muss der Aufrufer durch `expected_settings` ausdrücklich einschalten.

Dies kontrolliert den freigegebenen festen Programmablauf und die Metadaten
des Ergebnisses. Ein kompromittierter fremder Rechner kann weiterhin falsche
Angaben über seine tatsächlichen Rechenschritte machen. Die unabhängige Prüfung
von Modellgewichten, Datenherkunft und ungesehenen Aufgaben bleibt deshalb
erforderlich; Metadaten sind keine Hardwareattestierung.

## Nachweise

`tests/test_dispatch_settings020.py` prüft eine echte Einmalfreigabe mit
abweichender Lernrate, Fachbereich, Seed, Warmup, Batch und Akkumulation,
anschließend einen tatsächlichen Linux-HTTP-Worker und eine unabhängige
Sandboxprüfung. Falsche Sollwerte werden zurückgewiesen. Weitere Fälle prüfen
Parameteränderungen nach Vorbereitung, Injektion in alte Freigaben, unveränderte
alte Manifestformen und ungültige Werte vor einem Workerstart. Dies ist kein
praktischer Nachweis auf Windows oder einer GPU.
