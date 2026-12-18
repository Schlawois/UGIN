# Prüfstand 0.19.0

## Umfang und tatsächlich ausgeführte Prüfungen

Der vollständige Lauf in der CPU-Trainingsumgebung bestand **358 Tests ohne Überspringen** in **388,230 Sekunden**. [Vollständiges Protokoll](reports/v019/all-tests-final.log). Danach wurden die sechs zuletzt ergänzten Dienststartertests separat ausgeführt: **6 bestanden** in 0,701 Sekunden. [Dienststartertests](reports/v019/serviceunit-tests.log). Damit sind die 364 aktuellen Testfälle in der Trainingsumgebung ausgeführt und bestanden; die Zahl 364 bezeichnet nicht einen einzigen gemeinsamen Lauf.

Die Basissystemumgebung ohne optionales PyTorch wurde ebenfalls vollständig geprüft: **364 entdeckte Fälle, 296 bestanden, 68 wegen fehlender Trainingsabhängigkeit übersprungen**, keine Fehler, 139,728 Sekunden. [Basisumgebungsprotokoll](reports/v019/base-environment-tests-final.log). Dabei wurden zwei alte Dispatch-Testklassen korrigiert, die ihre optionale Trainingsabhängigkeit zuvor nicht als Voraussetzung markiert hatten.

Die PyTorch-Trainingsumgebung verwendet 2.14.1+cpu, die getrennte GPU-Umgebung 2.6.0+cu124. Die alte Modelllieferung und alle 14 geschützten Baseline-Dateien wurden erhalten. [Geschützte Hashes](reports/v019/protected.json). [Ruff für sämtliche Produktmodule](reports/v019/product-ruff.log), [Mypy mit geprüften Funktionskörpern für 13 aktuelle Module](reports/v019/current-mypy.log). Einzelne ältere Testdateien enthalten weiterhin Format-/Importstilabweichungen; sie wurden nicht als Produktfehler oder grüne vollständige Testdatei-Lintabnahme ausgegeben.

## Integration und Lernen

`test_learningplan019` führt zwei tatsächliche Curriculumrunden aus: kontrollierte Lernratenversuche, Warmstart der nächsten Runde, sechs Fächer, Validierung, Few-Shot-Vergleich und persistente Wissenseinträge. Identische Ausgangsgewichte und Daten werden in den Pilotversuchen geprüft. Es werden keine positiven Few-Shot-Erfolge erfunden. Die winzigen Modelle erfüllen die fachübergreifende Meisterungsbedingung nicht; das Niveau wird folgerichtig nicht erhöht. Abgeschlossene Runden werden bei erneuter Ausführung nicht erneut trainiert.

`test_metastudy019` prüft zusätzlich gleiche Architektur, Daten, Initialgewichte und final identischen Sampler-RNG bei verschiedenen Lernraten. Unvollständige Initialisierungen bleiben erhalten und lassen sich durch vollständig vorbereitete neue Jobs ersetzen. Manipulierte abgeschlossene Reviews werden abgelehnt. [Unabhängige Meta-Prüfung](reports/v019/meta-review-tests.log).

`test_studydata019` prüft die erzeugten Lösungen, Kontextbudgets, keine doppelten Fragen, Trainings-/Validierungs-/Sealed-Zuordnung und gleiche Familienzuordnung über Mathematik, Physik und Programmierung. Die formalen Sprachaufgaben und Rechen-/Logikfamilien sind eine begrenzte Forschungsgrundlage; sie beweisen kein allgemeines Sprachverständnis.

`test_exploration019` verbindet eine echte lokale Lernrunde mit tatsächlicher Modellgenerierung und zwei trainierten Graphkandidaten. Der Graphgewinner wird ins gemeinsame Tensorformat exportiert und die Beobachtung gespeichert. Keine Hauptmodellaktivierung. [Explorationslauf](reports/v019/exploration-tests.log).

## Architektur und unabhängige Übernahme

`test_graph_pipeline019` führt einen GRU-Graphen durch den gemeinsamen Trainer, Optimierer-Resume, Bundleexport, unabhängige Registryprüfung, ausdrückliche Aktivierung einer temporären Testregistry und isolierte Runtime-Inferenz. Das Leistungs-Gate besteht auf einer ausdrücklich einfachen technischen Konstantantwort-Aufgabe über sechs Fachlabels mit getrennten Aufgabenfamilien. Das ist ein echter Lern-/Übernahmetest, kein Nachweis allgemeiner Problemlösung oder autonom erfundener Architektur.

Ein zusätzlicher Vergleich von vier durchgehenden Updates mit zwei Updates plus exakter Fortsetzung erzeugt identische Gewichte und Samplerzustände, auch mit fachlichem Schwerpunkt und Replay. Die Graphgrammatik ist begrenzt; ausführbare neue Operatoren oder beliebige externe Python-Klassen sind keine Konfiguration.

## Forschung und experimenteller Code

Freie Feldnamen, Hypothesen, Solver und Prüfer werden angenommen oder vom tatsächlichen eigenen Modell erzeugt. Das kleine Ausgangsmodell lieferte beim dokumentierten Generierungsversuch ungültigen Code. Dieser Versuch wurde als `invalid_generation` erhalten. [Tatsächlicher Generierungsbericht](reports/v019/real-generation.json).

Korrekte und absichtlich falsche handgeschriebene Solver/Prüfer wurden in echten OS-Sandboxes geprüft. Referenzen bleiben außerhalb der Kandidatenprozesse; positive/negative Labels werden verborgen. Immer akzeptierende, immer ablehnende und falsche Prüfer werden abgelehnt. Das bestätigt die begrenzte Prüfmechanik, nicht die Fähigkeit des untrainierten Modells, selbst zuverlässig neue Wissenschaft zu betreiben.

Der zusätzliche echte Codevergleich einer handgeschriebenen Schleife mit einer handgeschriebenen Formel bestand sechs Summenfälle mit drei Wiederholungen je Quelle. Referenzmedian 0,165723 s, Kandidatenmedian 0,033357 s, beobachtetes Verhältnis 4,968. [Vollständiger Messbericht](reports/v019/codecompare-report.json). Die Zeiten enthalten Sandbox-/Python-Start. Dies ist weder eine allgemeine Beschleunigungsgarantie noch eine autonome Entdeckung. Eine bestandene Messung installiert keinen Code.

Der administrative Rollback wurde mit einer tatsächlichen, signiert freigegebenen Codeänderung in temporären Installationen getestet. Originalbytes und Integritätsmanifest wurden wiederhergestellt; Replay, spätere Änderung, andere beschädigte Dateien und geschützte Ziele wurden abgewiesen. [Rollbacktests](reports/v019/rollback-tests.log). Die 14 geschützten Quelldateien wurden dabei nicht verändert.

## GPU auf diesem Linux-PC

Der aktuelle integrierte GPU-Lernweg bestand mit **GTX 950M, Compute Capability 5.0, PyTorch 2.6.0+cu124 / CUDA 12.4**: zwei Pilotversuche mit identischen Gewichten und je einem Update, ein Hauptupdate, CPU-Auswertung, Bundleexport und Gedächtnis. [GPU-Bericht](reports/v019/controlled-gpu-report.json). Der sehr kleine NLL-Unterschied ist ein Funktionsbefund, keine neue allgemeine Fähigkeit.

Zusätzlich wurde das entstandene Bundle mit derselben CUDA-Python-Umgebung in der CPU-Modellsandbox für tatsächliche Inferenz geladen. [Inferenzprotokoll](reports/v019/cuda-env-cpu-inference.log). Die Desktopstarter wählen nun ebenfalls die eingerichtete Trainingsumgebung, sodass diese zusätzliche Laufzeit nach Aktivierung eines geprüften Modells zur Verfügung steht. Die ursprünglichen CPU- und GPU-Checkpointevidenzen aus 0.18 bleiben in [deren Prüfbericht](ABNAHME-v018.md) erhalten.

## Dienst, Grenzen und Wiederherstellung

Echte Tests prüfen Pause an einer sicheren Updategrenze, Checkpoint, Stop, Fortsetzung, doppelte Supervisorabwehr, gezielten Trainerabsturz und Wiederaufnahme. Der feste Compute-Lease serialisiert schwere Aufträge. Prozessbaumtests berücksichtigen Nachfahren in neuen Sessions, nachträglich entstehende Prozesse während Pause und Prozessgruppen, die beim Signalisieren schon verschwunden sind. [Kontrolltests](reports/v019/resource-review-tests-final.log).

Ein echter kurzlebiger systemd-Benutzerdienst wurde auf diesem PC gestartet, sein Supervisor gezielt beendet und **ein automatischer Neustart beobachtet**. Der Besitzerwunsch `pause` blieb erhalten. Danach wurden zwei tatsächliche Trainingsschritte samt Auswertung beendet. Der Testdienst wurde gestoppt und nicht als Autostart eingerichtet. [Dienst-/Kernelbericht](reports/v019/systemd-report.json).

Die tatsächlich gelesenen Kerneldateien zeigen `cpu.max = 200000 100000`, entsprechend zwei der vier verfügbaren CPU-Kerne, `memory.high = 3682603008` und `memory.max = 4091781120` Bytes. Diese Werte erfassen den gesamten Dienst-Cgroup. Das ist eine lokale Abnahme der Grenzen und Wiederaufnahme mit einem kleinen technischen Modell; kein Langzeit- oder OOM-Stresstest.

Die vorbereitete dauerhafte Unit wurde nicht aktiviert. Der direkte Hintergrundstart überwacht CPU/RAM laufend und hat konservative Reserven, aber ohne Cgroup keine harte Garantie gegen beliebig kurze Spitzen. GPU, VRAM und Temperatur werden gesondert überwacht. Fehlende Sensordaten gelten nicht als nachgewiesene Kühlung. [Betrieb](BETRIEB-019.md).

## Verteilung und verbleibende Geräteabnahmen

Der bestehende Integrationstest führt zwei echte HTTP-Worker-Runden aus: neue Weltdaten, USD-Antrag, ausdrückliche Testfreigabe, Training, Quarantäne, Hashbindung, unabhängige Modellprüfung und Warmstart. Erwartete Konfiguration und Schrittzahl werden bereits im Sandbox-Audit gebunden; manipulierte Ergebnisse erreichen die Leistungsprüfung nicht. Die SÜU-Gesundheitsantwort wird im Test kontrolliert ersetzt. Das ist keine produktive Prüfung getrennter Linux-Dienstkonten.

Der portable Worker-Funktionstest bestand auf diesem Linux-PC zwei Updates, CPU-Reload und einen Resume-Update. [Workerbericht](reports/v019/worker-cpu-report.json). Windows-Code, PowerShell-Starter und Abnahmekommando sind vorhanden. **Windows, ein zweiter physischer PC und die produktive SÜU/USD-/Selbstschutzinstallation mit getrennten OS-Identitäten wurden nicht praktisch abgenommen**, weil sie in dieser Sitzung nicht eingerichtet bzw. bereitgestellt waren. Lokaler Loopback ersetzt keine Mehrgeräteprüfung.

Die unbegrenzte Vision ist kein nachgewiesenes Ergebnis: kein universelles autonomes Forschen, keine beliebigen neuen neuronalen Rechenprinzipien, kein PC-weiter garantierter Schutz und keine AGI-/SI-Garantie durch längeres Training. Die dokumentierten begrenzten Wege sind ausführbar und prüfbar. Das lokale Hauptprofil wurde nur vorbereitet und bleibt bei `request=stop`; kein langfristiges Training und kein kostenpflichtiger Dienst wurden gestartet.
