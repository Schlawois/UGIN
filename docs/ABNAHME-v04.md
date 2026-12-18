# Prüfumfang und offene Anforderungen · 0.4.0

Stand: 17.10.2026. Diese Version implementiert eine deutlich erweiterte Forschungsstarterplattform. **Der gesamte langfristige Masterauftrag ist nicht erfüllt.** Eine belastbare Zusage, dass langes Training zu AGI, Superintelligenz oder Bewusstsein führt, ist nicht möglich.

## Eigene Modellleistung

Der ausgelieferte, selbst trainierte Byte-Transformer hat 33.571 Parameter, 600 übernommene Updates, Breite 32, vier Köpfe, eine Schicht und Kontext 128. Keine fremden Modellgewichte. Das dokumentierte Trainingsbudget umfasste drei Kandidaten; verschlechterte Kandidaten wurden verworfen. Echte Temperatursensoren waren aktiv; der Lauf dauerte etwa 120,5 Sekunden und erreichte die Temperaturpause.

| Messgröße | Ergebnis |
|---|---:|
| Antwort-Byteverlust vor Training | 5,813 |
| Antwort-Byteverlust nach übernommenem Training | 2,093 |
| Bytegenauigkeit in dieser Validierung | 46,01 % |
| Vollständig korrekte freie Antworten | 2/12 = 16,67 % |

Die letzten beiden Zahlen messen verschiedene Dinge. Teacher-forced Bytevorhersage ist deutlich leichter als eine ganze richtige Antwort. Der kleine Prüfbestand belegt keine allgemeine Sprach- oder Fachkompetenz. Rechenwerkzeuge und Syntaxprüfer zählen nicht zur neuronalen Leistung. Frühere MLP-Messungen aus 0.1 sind historisch und dürfen nicht als Sprachmodellleistung dieser Version gelesen werden.

## Tatsächlich ausgeführte Prüfungen

- 145 automatisierte Tests: numerische Transformergradienten, Kausalmaske, Optimizer/Frieren, Datenfamilien und Split, Checkpoints/Schäden, Kandidatenübernahme/-verwerfen, Fachlebenszyklus, Freigabe-Replay/Sitzung/Frist, getrennte Besitzerrolle, Datenfreigabe ohne Import veränderlichen Modellcodes, Rootworker in temporären Testpfaden und reale OS-Sandbox. Einzelne ältere Tests betreffen weiterhin die historische MLP-Regression.
- Drei-Prozess-Integration: echter Unix-IPC, reale Einmalcodes, 16 extern bewertete Codefälle in OS-Sandbox, Installation einer Erweiterung in temporärer Testinstallation, freigegebene synthetische Psychologiedaten und tatsächlich trainierter Fachadapter. Antwortverlust sank dort von 2,3990 auf 2,3124. SÜU/USD blieben nach OneBrain-Stopp erreichbar.
- Echte öffentliche HTTPS-Quelle durch Chat → USD → Reader gelesen und mit Quellenprovenienz gespeichert. Kein Upload und keine Kontaktaktion ausgeführt.
- Tatsächlicher Xvfb/Tk-GUI-Render mit laufendem Hintergrundtraining: Rechenantwort und Zwischenablage korrekt, über 200 GUI-Takte in acht Sekunden, unabhängiger Sicherheitsstatus erreichbar. Screenshot in `desktop-v04.png`.
- Statische Pythonprüfung mit Ruff und mypy sowie Shellsyntaxprüfung. Bandit-Rohbericht und Einordnung liegen bei; Werkzeugfunde werden nicht als Sicherheitszertifikat interpretiert.

Detaillierte Logs: `docs/reports/v04/`. Die Prozessintegration und GUI liefen im Entwicklungsmodus mit derselben UID. Der Integrations-Trainer verwendete ausdrücklich einen simulierten 45-°C-Sensor; das reale Seedtraining verwendete echte Sensoren. Die Rootwartung wurde nur in temporären Testpfaden mit simulierten Administratorrechten ausgeführt.

## Wesentliche offene Punkte

- **Echte Installation und Abnahme auf dem Zielgerät:** getrennte Konten, systemd-Isolation, Rechte, physische GUI, Sensoren und vollständige Wiederherstellung wurden nicht unter Root auf deinem Linux-Mint-Rechner geprüft.
- **Leistungsfähige allgemeine Sprache und Programmierung:** nicht erreicht. Der kleine Modellstand ist häufig falsch oder unverständlich; geeignete große Lehrdaten, Rechenressourcen und weitere Forschungsarbeit fehlen.
- **Beliebige autonome Selbstentwicklung:** nicht erreicht. Fachadapter, Curriculum und Schichtwachstum sind begrenzt. Quellcodeänderungen haben enge Modulgrenzen, begrenzte Tests und benötigen unabhängige Administratorfreigabe.
- **Allgemeine Wahrheit, wissenschaftliche Entdeckung und Selbstbewertung:** nicht erreicht. Lehrdaten können falsch sein; Themenfilter und einzelne Extraktoren beweisen keine Wahrheit. Neue unabhängige Prüfaufgaben bleiben nötig.
- **PC-weiter Schutz vor realen Hackern/Malware:** nicht erreicht. SÜU prüft Integrität, USD begrenzt Aktionen, das lernende Sicherheitslabor verwendet synthetische Fälle. Kein vollständiges IDS, Antivirus oder autonomer Gegenangriff.
- **Universelle Gerätefernsteuerung und Kontaktkanäle:** nicht implementiert. Keine beliebige Tabletübernahme, kein allgemeiner Mail-/Messengerclient. Downloads bleiben in Quarantäne.
- **Automatisches vollständiges Disaster-Recovery und Hardwareauthentisierung:** offen. Sicherungen und enger Rootworker sind vorhanden, Wiederherstellung ist Administratorarbeit.

Die Starterplattform lässt sich weiterentwickeln und trainieren. Sie ist kein fertiger universeller KI-Keim mit garantierter späterer Superintelligenz.

## Änderungen in 0.3

14 zusätzliche Prüfungen decken konkrete Strukturfreigabe, fehlende Freigabe ohne Trainingsstart, Replay/Parallelverbrauch, Timeout, Uhr-Rücklauf, Modell-/Datenabweichung, Neustart, Abbruch und geschützten Kern ab. Nach genehmigter Strukturänderung wird der zugrunde liegende Korpus nicht mehr automatisch vor dem Experiment erweitert. In 0.3 erzeugten Plateau und neue Lehrdaten nur Strukturvorschläge; mit Dauerfreigabe in 0.4.0 können daraus automatisch geprüfte Kandidaten werden. Der ausgelieferte Modellstand bleibt unverändert; Training in Integrationstests betrifft weggeworfene Testkopien. Historische Modellmessungen sowie der erste Screenshot stammen aus 0.2 und sind entsprechend dort archiviert.

## Dauerhafte Freigabe und Abbau in 0.4.0

Auf ausdrücklichen Besitzerwunsch ist die dauerhafte Modellstrukturfreigabe in der geschützten Standardpolicy aktiviert. Nach Neustart bleibt sie aktiv. Ein realer Drei-Prozess-Test prüft das ohne Modelltraining. Weitere Tests prüfen fehlende Erweiterung auf Kern/Sicherheitsfunktionen, falschen Vorschlagshash, Widerruf vor Übernahme sowie tatsächlich entfernte Adapter-/Optimizerparameter und Zusatzschichten. Der unveränderte Einmalmodus wird weiterhin separat geprüft. Insgesamt sind zwölf neue Testfälle gegenüber 0.3 vorhanden.

Die Freigabe gilt nur innerhalb der implementierten Modellstrukturfunktionen und Ressourcenbudgets. Sie erlaubt keine beliebige Hostdateilöschung oder ungeprüfte produktive Quellcodeänderung. Entfernen eines Adapters beweist kein vollständiges Vergessen seines Fachwissens; alte Backups bleiben erhalten. Ein komprimierter Kandidat darf höchstens +0,005 Antwortverlust bei unveränderten übrigen Prüfgrenzen aufweisen. Die frühere Beschreibung „jede Strukturänderung braucht erneut einen Code“ gilt ab dieser Version nur noch nach Widerruf der Dauerfreigabe.

Der mitgelieferte Trainingsstand ist weiterhin identisch zu 0.2/0.3. Die Fähigkeit, durch Training Superintelligenz zu erreichen, wurde nicht nachgewiesen. Allgemeine Lernfähigkeit und geeignete Architektur sind selbst ungelöste Forschungsfragen; reine Trainingsdauer ersetzt fehlende Software, Daten, Wahrnehmungs- oder Handlungsschnittstellen nicht.

## Aufgabenorientierter Lernweg · 0.4

Die vollständige Testsuite umfasst jetzt 145 Fälle. Neu geprüft werden Nutzeraufgaben und tatsächliche Lösungshistorie, mathematisch äquivalente Referenzen, unbelegte Behauptungen ohne Erfolgsgutschrift, Korrekturen und Referenzrevisionen, Widerruf und Neustart, Schutz versiegelter Antworten, sichere Eingabelimits, Memorysuche mit Herkunft sowie Fokus-/Wiederholungsbatches ausschließlich aus Trainingsfamilien.

Ein weiterer realer Drei-Prozess-Test speichert 30 Nutzeraufgaben, erzeugt vier Antworten mit dem ausgelieferten Modell, bewertet diese gegen den exakten Rechner und übernimmt die Lehrdaten erst nach echtem USD-Einmalcodeablauf in den gemeinsamen Korpus. Alle vier neuronalen Antworten waren falsch. Das zeigt einen funktionierenden Fehler-/Lehrdatenweg, keine erhöhte Modellkompetenz. Der Korpus wuchs von 594 auf 624 Beispiele; Modellupdates waren in diesem Test null. Andere Integrationstests trainieren weiterhin ausschließlich verworfene temporäre Testkopien.

Die neue Lehrdatenfreigabe prüft technische Herkunft, Umfang und Datensplits; eine allgemeine semantische Wahrheitsprüfung existiert nicht. Die Richtigkeit vorgeschlagener Lehrantworten muss geprüft werden. Bei Korrekturen widersprüchliche alte Datensätze widerrufen, neu laden und erst danach neue Daten freigeben. Der alte Stand wird nicht heimlich durch einen bloßen Chatvorschlag überschrieben.

Der in dieser Auslieferung enthaltene Modellstand ist unverändert. Seine bekannten Sprachgrenzen bleiben bestehen. Die Plattform ist keine fertig nachgewiesene universelle Lernarchitektur und kein Nachweis eines Wegs zur Superintelligenz. Zusätzlich zur Zielhardware-Abnahme fehlen weiterhin zuverlässige allgemeine Sprach-/Projektkompetenz, umfassende wissenschaftliche Quellenprüfung sowie beliebige Wahrnehmungs- und Handlungsschnittstellen. Weitere Softwareentwicklung und Forschung bleiben notwendig.
