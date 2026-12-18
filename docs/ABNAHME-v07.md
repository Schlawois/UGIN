# Prüfumfang und offene Anforderungen · 0.7.0

Stand: 18.10.2026. Diese Version ergänzt strukturierte Zustandsausgabe mit denselben Textgewichten, ein eigenes lokales Erfahrungsmodell und wiederverwendbare Teilfolgen. Das Entwicklungsprinzip steht in [DYNAMIK.md](DYNAMIK.md): Lernfunktionen dürfen sich verändern; geschützte Regeln und ihre Durchsetzung bleiben erhalten.

## Tatsächliche neue Funktionen

- Der neue Modus `adaptive` kombiniert strukturiertes Dekodieren, gelernte lokale Erfahrungseffekte und budgetierte Planung. Es handelt sich um einen hybriden Entwurf mit handgewählten Merkmalen und Heuristiken, kein rein neuronal gemeinsam trainiertes allgemeines Weltmodell.
- Nur Trainingswelten und nachgerechnete Trainings-Episoden liefern Erfahrungsregeln. Die Referenzphysik wird beim Lernen/Prüfen benutzt, nicht bei der Aktionswahl. Ungesehene oder widersprüchliche Erfahrungen führen zur strukturierten Transformer-Vorhersage zurück. Ein gültiges Ausgabeformat bedeutet keine richtige Physik.
- Teilfolgen von zwei bis acht Schritten benötigen Stütze auf mindestens zwei Trainingskarten. Sie werden über vorhergesagte Zwischenschritte erneut bewertet; ausgeführt wird nur die erste elementare Aktion. „Übertragbar“ in technischen Zählern bezeichnet diese Mindeststütze und ist keine Erfolgsgarantie auf neuen Aufgaben.
- Besitzer können Abruf und Teilfolgen abschalten, deren Bestände begrenzen und Kandidaten zurücksetzen. Modell und Teilfolgen werden gemeinsam in einem geprüften JSON-Zusatzcheckpoint gespeichert. Ältere Kandidaten laden weiterhin.

## Echter Vergleich mit gleichen Gewichten und Prüfwelten

Ein temporärer Kandidat lernte an 16 Trainingskarten und erhielt zwei tatsächliche neuronale Gradientenupdates. Die Erfahrungsfunktionen sammelten 47 lokale Muster und 64 Teilfolgen; 24 Teilfolgen erfüllten die Mindeststütze auf verschiedenen Trainingskarten.

| Messgröße | Ergebnis |
|---|---:|
| Einfache Validierungswelten vor / nach Lernen | 2/2 → 2/2 |
| Kombinationswelten vor / nach Lernen | 0/2 → 0/2 |
| Versiegelte Kombinationswelten nach Lernen | 0/2 |
| Zustandsvorhersage auf tatsächlich ausgeführten einfachen Prüfschritten | 0 % → 80 % |
| Zustandsvorhersage auf tatsächlich ausgeführten Kombinationsprüfschritten | 0 % → 43,75 % |
| Zustandsvorhersage auf versiegelten Prüfschritten | 50 % |

Ein zusätzlicher Vergleich verwendete dieselben trainierten Textgewichte und exakt dieselben einfachen Prüfwelten. Mit Erfahrungsabruf und Teilfolgen wurden 80 % der ausgeführten Folgezustände richtig vorhergesagt, ohne beide 0 %. Beide Varianten lösten 2/2 Aufgaben. Das zeigt in dieser kleinen Stichprobe einen Beitrag zu Zustandsvorhersagen, keine erhöhte Aufgabenlösungsquote oder allgemeine Intelligenz. Der einfache Aufgabenerfolg war bereits vor dem Lernen vorhanden und kann aus Exploration entstehen.

Berichte enthalten Seed, Konfiguration, Abrufzahlen und tatsächliche Ergebnisse. Es gibt keinen Nachweis einer allgemeinen Sprach-, Programmier- oder langfristigen Planungsverbesserung. Liefergewichte und aktives Hauptmodell blieben unverändert. Der bestehende Gewichtstransfer prüft weiterhin reine neuronale Leistung und frühere Fächer; er übernimmt nicht automatisch diese zusätzlichen Erfahrungsmodelle in den allgemeinen Chat.

## Automatisierte Prüfungen

211 verschiedene Tests bestanden in vollständigen Modulgruppen. Neue Fälle prüfen insbesondere:

- Übertragung lokaler gelernter Effekte auf neue Kartentopologien, ohne Referenzphysik bei der Vorhersage;
- Ablehnung falscher Labels, Prüffamilien, ungültiger Effekte und Hostbefehle;
- gültige strukturierte Ausgabe mit einem echten kleinen Transformer sowie Abbruch und Kontextgrenzen;
- erfolgreiche Lehrfolgen, Mindeststütze auf mehreren Karten und Begrenzung gespeicherter Makros;
- Ausführung nur einer elementaren Aktion aus einem Makro, korrekte erste Vorhersage und Abbruch bei unvollständigen Zwischenfolgen;
- persistente Erfahrungs-Checkpoints, Beschädigung, Rückfallstand und alte Checkpointformate;
- Besitzersteuerung und unveränderte Fingerabdrücke ausgewählter geschützter Manifeste und Sicherheitsmodule.

Ergänzend liefen echte neuronale Laborläufe, erneutes Laden der Erfahrungsdaten, Besitzersteuerung über lokale IPC, Drei-Prozess-Integration mit Datenfreigabe/Einmalcodes/OS-Sandbox/Fachadaptertraining sowie Tk-/Xvfb-Oberfläche mit Chat und Zwischenablage. Die Testtrainer verwendeten ausdrücklich einen simulierten 45-°C-Sensor. Die Entwicklungsdienste liefen mit derselben UID, ohne Rootinstallation auf dem Zielgerät.

Ein Prozessstart überschritt unter paralleler Testlast das bisherige Fünf-Sekunden-Fenster. Demo und Prozessprüfung warten jetzt begrenzt bis zu 30 Sekunden und melden einen fehlenden Start ausdrücklich. Dies ändert keine Dienstrechte oder Sicherheitsprüfungen.

Ruff E4/E7/E9/F/I, mypy einschließlich check-untyped-defs, Python-3.10-Syntax und Shellsyntax wurden geprüft. Rohberichte liegen unter `docs/reports/v07/`. Diese Prüfungen sind kein allgemeines Sicherheitszertifikat.

## Schutzgrenzen und offene Arbeiten

Kern-/Policymanifeste sowie die geprüften Module für USD/SÜU, Selbstschutz, Referenzphysik und relevante Schutzregeln sind gegenüber 0.6 unverändert. Die bestehende Liste bearbeitbarer Modellmodule enthält nun zusätzlich `worldmodel` und `skills`. Wartungs-/Installationspfade tragen die neue Versionsnummer; die Regeln des Wartungsverfahrens wurden nicht erweitert. Ein Modellgewinn verleiht keine weiteren Upload-, Kontakt-, Datei- oder Administratorrechte.

Die geschützte Installation mit getrennten Konten, Dateirechten und Ressourcenisolation muss auf dem Zielgerät geprüft werden. Die gleiche-UID-Demo kann keine tatsächliche Nichtbeeinflussbarkeit der Sicherheitsdienste garantieren.

Die native Textarchitektur bleibt klein und auf CPU-Budgets begrenzt. Lange allgemeine Textkontexte, gemeinsam neuronal trainierter allgemeiner Gedächtnisabruf, andere Weltphysiken, Wahrnehmungs-/Handlungskanäle und zuverlässige autonome Forschung benötigen weitere Entwicklung. Ein PC-weites Antivirus/IDS oder beliebige Gerätefernsteuerung sind nicht implementiert.

Die ausgelieferten eigenen Textgewichte bleiben bei 600 übernommenen Updates und 33.571 Parametern. Die historische freie Sprachleistung von 2/12 Antworten ist keine neue Messung dieser Version. Frühere Abnahmen bleiben in [ABNAHME-v06.md](ABNAHME-v06.md) erhalten. Das System ist eine weiterentwickelte Forschungsplattform, keine bereits vollständige universelle Starterarchitektur.
