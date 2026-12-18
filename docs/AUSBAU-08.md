# Ausbau 0.8: gemeinsame Lernwege und zweite Weltphysik

Diese Version ist ein weiterer ausführbarer Forschungsstand. Zuverlässige allgemeine Sprache, selbständige Forschung und eine spätere Superintelligenz sind damit weder fertiggestellt noch durch Trainingsdauer zugesichert.

## Größerer Kontext und Training

```text
Kontext: 512
Training starten
```

Der Antrag läuft über den bestehenden, an Modell- und Datenstand gebundenen USD-Strukturweg. Die vom Besitzer freigegebene dauerhafte Strukturpolicy gilt auch hier; bei Widerruf gilt wieder die konkrete Freigabe. Ein Antrag allein verändert keine aktiven Gewichte. Der trainierte Kandidat muss die bisherigen Erhaltungsprüfungen bestehen. Nur Vergrößerungen sind hier erlaubt.

Die Architektur unterstützt 16 bis 1.024 UTF-8-Bytes Kontext, keine 1.024 Sprach-Tokens. Kombinationen aus Kontext, Schichten und Breite müssen außerdem eine konservative Speicherabschätzung bestehen. Das ist keine gemessene Höchstbelegung oder Betriebssystem-Speichergrenze. Die Prüfung verändert keine systemd-Grenzen. Selbst bei 1.024 Bytes passen lange Dokumente weiterhin nicht vollständig hinein; Ausgabe und Repräsentation verwenden begrenzte Fenster, kein unbegrenztes Gedächtnis und keinen KV-Cache.

Das Training teilt einen logischen Viererbatch bei Bedarf in kleinere Teile. Gradienten und Verlust werden nach tatsächlich bewerteten Bytes gewichtet und erst danach gemeinsam mit Adam aktualisiert. Damit bleibt die Mischung aus Fachfokus und Wiederholung erhalten. Ein Abbruch zwischen Teilen verwirft den noch nicht übernommenen Schritt. Ein numerischer Vergleich zwischen Viererbatch und vier Einzelteilen prüft diese Eigenschaft.

## Fachübergreifender Gedächtnisabruf

```text
Erinnern: Energie und Bewegung
```

Der Abruf benutzt die verborgene Repräsentation desselben selbst entwickelten Transformers, kein fremdes Embeddingmodell. Aus höchstens 32 lexikalisch vorgewählten aktiven Trainingsbeispielen aller Fächer werden maximal fünf Treffer ausgewählt. Modell- oder Datenänderungen verwerfen den Vektorcache. Antworten behalten Quelle und Fach. Validierungs- und versiegelte Beispiele werden nicht angeboten.

Der Rangwert ist eine handgesetzte Mischung aus Vektorähnlichkeit und Wortüberschneidung. Er ist weder kalibrierte Sicherheit noch ein Wahrheitsurteil. Wegen der schwachen Sprachgewichte kann der Abruf unpassend sein. Treffer werden nicht automatisch zu neuen Lehrdaten oder als Modellantwort ausgegeben. Die vorhandene Aufgabenakte und explizite Lehrdatenfreigabe bleiben erforderlich.

## Schaltlabor

```text
Weltlabor einstellen: {"switch_bits":4,"train_worlds":4,"test_worlds":2,"updates":2,"seconds":60}
Schaltlabor starten
Schaltlabor
Weltlabor stoppen
```

Im Desktop gibt es zusätzlich eine Schaltlabor-Schaltfläche. Start und Stopp teilen die Koordination mit dem Weltlabor; paralleles Kandidatentraining wird verhindert.

Ein Schalter kippt mehrere gekoppelte Bits. Ziel ist ein vorgegebenes Bitmuster. Die Weltgröße ist zwischen drei und acht Bits einstellbar; volle lineare Unabhängigkeit der Kopplungen garantiert erreichbare Ziele. Die geschützte Referenzphysik erzeugt Trainingsbeschriftungen und prüft tatsächliche Aktionen. Ein geteilter SHA-basierter Familiensplit trennt ganze Kopplungstopologien unabhängig vom Ziel. Referenzsuche darf Lehraktionen erzeugen, wird aber nicht vom Planer als Lösungsorakel verwendet.

Eigene Trainingsversuche lernen eine kleine Tabelle aus vorherigem Bit, sichtbarer Kopplung und nachfolgendem Bit. Diese Darstellung und die Experimente sind von uns vorgegeben; UGIN hat sie nicht selbst erfunden. Fehlende Regeln werden durch begrenzte binäre Zustandsausgabe desselben Transformers ersetzt. Die Aktionsrangfolge benutzt ebenfalls seine Gewichte. Die Planung kombiniert vorhergesagte Zustände mit einer vorgegebenen Hamming-Heuristik und festen Suchbudgets.

Schaltbeispiele trainieren denselben neuronalen Kandidaten wie Text- und Labyrinthbeispiele. Bestehende Beispiele bleiben für Wiederholung im gemeinsamen Korpus. Kandidatencheckpoint, Kopplungsregeln und bisherige Labyrinth-Erfahrungen werden zusammen gespeichert und über Hashwerte geprüft. Das Hauptmodell bleibt unverändert. Die bisherige Laborübernahme prüft Labyrinth- und Textleistung; eine gemeinsame produktive Freigabeprüfung für beide Weltarten ist noch offen. Das Labor ist kein universeller Simulator und keine automatische Erfindung neuer Physik.

## Begrenzte Dateitriage

```bash
.venv/bin/python -m ugin filecheck --file /absoluter/pfad/zur/datei
```

Dies ist ein Besitzerwerkzeug, keine neue Datei-Leseberechtigung des Modells. Lokale reguläre Dateien bis 256 KiB werden ohne Symlink-Folgen geprüft. Downloads durchlaufen weiterhin die USD-Freigabe und landen in Quarantäne. Danach wird ein JSON-Befund mit Dateihash geschrieben. Bei Überschreiten des Analysebudgets bleibt die Datei ungeprüft in Quarantäne.

Erkannt werden einige ELF-/PE-/Skript-Signaturen, PDF-Aktivinhaltsmarker und ZIP-Metadaten wie Pfadüberschreitungen, Symlinks, ausführbare Mitglieder, Verschlüsselung und auffällige Expansionsgrößen. ZIP-Mitglieder werden weder gelesen noch entpackt; keine Datei wird ausgeführt oder automatisch freigegeben. Das ist heuristische Triage, kein vollständiger Malware-Scanner und kein trainierter autonomer Selbstschutz. Formatdetails basieren auf der offiziellen [Python-ZIP-Dokumentation](https://docs.python.org/3/library/zipfile.html); kein fremder Implementierungscode oder fremde Modellgewichte wurden übernommen.

## Schutzrahmen und Entwicklungsänderungen

Kern und Standardpolicy sind gegenüber 0.7 bytegleich. Auch SÜU, Defender, Probeumgebung, Trainingsfreigabe, gemeinsame IPC-Grenzen, Werkzeugregeln, Rechercheberechtigungen und Labyrinthreferenz sind unverändert. Zwei geschützte Dateien wurden in dieser Entwicklung gezielt erweitert: `structure_policy.py` akzeptiert ausschließlich das eng begrenzte Kontextschema; `security.py` ergänzt den Quarantäne-Befund. Diese Änderungen stammen vom Entwickler, nicht aus Modell-Selbständerung. Sie schaffen keine neuen Netzwerkziele oder Freigaben.

Die alte Prüfbasis `tests/protected-v06.json` bleibt zur Historie erhalten. `tests/protected-v08.json` hält die geprüften neuen Hashwerte fest und nimmt `fileguard.py` und `switches.py` als weitere geschützte Module auf. Alle vier bleiben außerhalb der Liste veränderlicher Modellmodule. Neue veränderliche Module sind `capacity`, `retrieval` und `switchlab`; Änderungen dieser Module können keine Betriebssystem- oder USD-Rechte vergeben.

Der Entwicklungsmodus unter derselben Benutzerkennung ist weiterhin keine wirksame OS-Trennung gegen kompromittierten Modellcode. Die produktive Installation mit getrennten Dienstkonten wurde auf diesem Rechner nicht durchgeführt. Sicherheitsbehauptungen gelten nur innerhalb der jeweils tatsächlich geprüften Grenze.
