# Dauerhafte Trainingsabstammung ab 0.20

Der bisherige Abbruch nach 32 verschiedenen Trainingsdatensätzen ist für neue
Trainingsläufe beseitigt. Checkpoints und Tensorbundles behalten sämtliche
Datensatzprüfsummen und die Hashes aller bereits offengelegten Aufgabenfamilien.
Die Historie wird weder abgeschnitten noch regelmäßig zurückgesetzt.

## Format und Grenzen

Neue Checkpoints verwenden Schema 2; neue Tensorbundles mit vollständigem
Familienbeleg verwenden Schema 3. Die Tensoren bleiben unkomprimierte NPY-Werte
ohne Pickle. `lineage.bin` enthält je SHA256-Wert 32 Byte statt einer wachsenden
JSON-Liste. Die kleine JSON-Beschreibung enthält Anzahl und Prüfwurzeln für die
Datensätze, Familien und den gesamten Abstammungsbeleg. Familiennamen selbst
werden im Beleg nicht gespeichert.

Die Grenzen sind ausdrücklich festgelegt: 65.536 unterschiedliche Datensätze,
262.144 unterschiedliche Familien und höchstens 10.485.777 Byte binärer
Abstammungsbeleg. Bei Erreichen dieser Speichergrenzen wird ein neuer Beleg
abgelehnt; vorhandene Nachweise bleiben vollständig erhalten. Diese Grenzen
begrenzen Parser- und Speicherbedarf. Sie sind kein Versprechen unbegrenzten
Speichers.

Alle Familien eines gelieferten Datensatzes zählen als offengelegt, einschließlich
Validation und Sealed. Eine unabhängige Abschlussprüfung darf daher keine dieser
Familien erneut als unbekannte Prüfaufgabe verwenden. Die Ausschlussprüfung
verwendet exakte SHA256-Hashwerte, keine verlustbehaftete Zusammenfassung oder
Bloom-Filter. Wie andere SHA256-Nachweise setzt sie Kollisionsresistenz voraus.

## Unabhängige Prüfung einer weiteren Runde

Der Koordinator übergibt das tatsächlich freigegebene Initialbundle zusammen mit
dem aktuellen Datensatz:

```python
registry.assess(
    candidate_checkpoint,
    current_dataset,
    independent_audit_dataset,
    initializer_bundle=approved_initializer,
    baseline=current_legacy_model,  # nur ohne bereits aktives Registry-Modell
)
```

Der isolierte Prüfer bildet den erwarteten Beleg aus dem vertrauenswürdigen
Initialbundle und dem vollständigen aktuellen Datensatz neu. Der Kandidat muss
genau diesen Beleg tragen. Ein Worker kann alte Familien weder entfernen noch
die Prüfung durch eine als unvollständig deklarierte Historie umgehen. Der
Registry-Prozess rekonstruiert die Vereinigung erneut aus den gelieferten
Quelldaten und kontrolliert die Initialbundle-Prüfsumme. Der Bericht enthält
kleine Prüfwurzeln und Zählungen; die vollständige Historie verbleibt im Modell.

`reference_baseline=parent_bundle` erlaubt einen isolierten Architekturvergleich
in einer leeren Registry. Dann werden zusätzlich alle belegten Elternfamilien
aus den Prüfaufgaben ausgeschlossen. Dieser Bericht berechtigt nicht zur
Aktivierung als Hauptmodell. Ein solcher Vergleich benötigt einen vollständigen
Familienbeleg des Elternbundles.

Ein Nachweis der verwendeten Eingabedateien und Aufträge beweist nicht
kryptographisch, wie ein fremder Rechner seine Gewichte tatsächlich berechnet
hat. Die separate Modellprüfung und die Vertrauensgrenze des freigegebenen
Initialbundles bleiben erforderlich.

## Bestehende Modelle migrieren

Schema-1-Checkpoints und Schema-2-Bundles bleiben lesbar. Alte Metadaten kennen
jedoch nur Datensatzprüfsummen. Fehlende Familien werden nicht erfunden. Für einen
vollständigen Beleg müssen alle ursprünglich aufgeführten Datenbanken vorliegen:

```bash
python -m ugin.lineage bootstrap-bundle \
  --bundle /pfad/altes-modell.npz \
  --data /pfad/erster-datensatz.sqlite \
  --data /pfad/zweiter-datensatz.sqlite \
  --output /pfad/neues-modell-mit-abstammung.npz
```

Die Migration kontrolliert, dass die gelieferten Datensätze genau die behauptete
vollständige Historie abdecken. Sie ändert keine Gewichte und überschreibt keine
Datei. Eine bereits als unbekannt oder unvollständig deklarierte Quellenhistorie
kann damit nicht nachträglich als vollständig ausgegeben werden. Der bisherige
Prüfpfad mit bis zu 32 expliziten Quelldateien bleibt für ältere Modelle erhalten;
längere Ketten verwenden ein geprüftes Initialbundle mit binärem Familienbeleg.

Intern setzt `lineage.attach(model, payload, history_complete=True)` den Beleg
und die vollständige Kompatibilitätsansicht `model.training_history`.
Architekturänderungen mit übernommenen Gewichten müssen auch
`model.training_lineage` übernehmen. Ein vollständig neu zufällig initialisiertes
Modell erbt keine Elternabstammung allein dadurch, dass es mit diesem Elternmodell
verglichen wird.

## Nachweise

`tests/test_lineage020.py` trainiert tatsächlich eine Kette mit 34 verschiedenen
Datensätzen. Geprüft werden vollständige Historie, binäres Wiederladen, eine echte
isolierte Registry-Prüfung, Ablehnung einer schon in Runde 1 offengelegten Familie,
Prüfung der Elternfamilien beim Architekturvergleich, Legacy-Migration sowie
Manipulation und Größenlimits. Die Testaufgaben sind technische Fixtures; diese
Prüfungen belegen Herkunftserhalt und Prüftrennung, keine allgemeine Intelligenz.
