# Prüfumfang und offene Anforderungen · 0.5.0

Stand: 18.10.2026. Neu ist das gemeinsame Weltlabor aus Generator, Mini-Sprache, neuronaler Folgezustandsvorhersage, begrenzter Planung, Transferprüfung und Architekturvergleich. Die langfristige Vision einer universellen oder übermenschlichen KI ist weiterhin nicht vollständig umgesetzt und durch Trainingsdauer allein nicht garantiert.

## Neue Funktionen und Grenzen

Welten haben 3–12 Zellen pro Seite, innerhalb zusätzlicher Kontext- und Laufzeitgrenzen. Der Besitzer kann Größe, Automatikgrenzen, Episodenlänge und Lernbudgets einstellen. Ein einfacher Regler passt die Größe anhand vollständiger Validierungen an. Fortsetzbare Modellkopien vergleichen Politik, gelernte Ein-Schritt-Vorausschau und eine zusätzliche Schicht. Zufallsinitialisierungen, mehrere Trainingsrunden, vorherige Checkpointzeiger und begrenzte Berichtshistorie sind vorhanden. Die genaue Bedienung steht in [WELTLABOR.md](WELTLABOR.md).

Die Welten bestehen aus Labyrinthen, Schlüssel, Tür und drei kombinierbaren Zielen. Die Vorausschau nutzt strukturierte Ziele und eine handgeschriebene Heuristik. Die Mini-Sprache ist keine allgemeine deutsche Sprache. Referenzphysik und Aktionsauswahl sind algorithmisch getrennt, laufen aber im selben Prozess. Das Labor ersetzt das aktive Chatmodell nicht automatisch.

## Tatsächlich gemessen

Der neuronale Integrationstest führte für alle drei Varianten jeweils zwei echte Gradientenupdates und vollständige Vorher-/Nachherprüfungen aus. Keine Variante löste eine Validierungs- oder Transferwelt; auch die zwei versiegelten Endprüfungen wurden nicht gelöst. Erfolge werden durch den Simulator aus ausgeführten Aktionen ermittelt, nicht aus Behauptungen des Modells. Wiederaufnahme nach Prozessneustart und unveränderte aktive/ausgelieferte Gewichte wurden geprüft. Die zwei Updates sind ein Funktionstest, kein hinreichender Lernversuch.

Die vollständige automatisierte Testsuite umfasst 168 Fälle, die in drei vollständigen Gruppen ohne Überspringen bestanden wurden. Ein früherer zusammenhängender Lauf wurde durch SIGTERM beendet; die Gruppenläufe prüfen sämtliche Testmodule. Neu geprüft werden reproduzierbare erreichbare Welten bis 12 × 12, Schlüssel-/Türphysik, Zielkonjunktionen, topologischer Datensplit, Ausschluss von Prüfwelten aus Lehrdaten, neuronale Auswahl ohne Suchorakel, echte Erfolgsprüfung, ungültige Vorhersagen, Abbruch, Größenregler, Budgets, Welt-/Wiederholungsbatches, Checkpoints, Beschädigung, Neustart, Zurücksetzen und Erhalt des aktiven Modells.

Reale Drei-Prozess-Integration prüft weiterhin Datenfreigabe, Einmalcodes, isolierte Codefälle, temporäre Installation und Lernen eines neuen Fachadapters. Xvfb/Tk rendert die Desktopoberfläche mit den neuen Laborbedienelementen; Chat und Zwischenablage funktionieren während Hintergrundtraining. Prozess- und GUI-Tests verwenden dieselbe UID im Entwicklungsmodus und einen ausdrücklich simulierten 45-°C-Sensor. Die produktive Temperaturkontrolle wurde nicht deaktiviert. Die OS-Testlabore verwenden tatsächliche bubblewrap-Isolation; die Rootwartung wird ausschließlich in temporären Testpfaden simuliert.

Ruff, mypy einschließlich untypisierter Funktionskörper und Shellsyntax werden geprüft. Rohberichte liegen unter `docs/reports/v05/`. Diese Prüfungen sind keine Sicherheitszertifizierung. Ein erster Lauf ohne lokale Socketberechtigung scheiterte an der Ausführungsumgebung; die betroffenen Tests wurden nach Berechtigung mit echten Sockets erneut geprüft.

## Bestehender Modellstand

Der ausgelieferte eigene Byte-Transformer bleibt unverändert: 33.571 Parameter, 600 übernommene Updates, Breite 32, vier Köpfe, eine Schicht, Kontext 128. Die früher dokumentierte Validierung maß Antwort-Byteverlust 2,093 und Bytegenauigkeit 46,01 %. Nur 2 von 12 frei erzeugten Antworten waren vollständig korrekt. Die letzte Aufgabenakte-Prüfung aus 0.4 löste keine der vier geprüften Nutzeraufgaben. Diese Zahlen sind historisch und belegen keine neue Weltkompetenz.

Keine fremden Modellgewichte wurden übernommen. Sicherheitsdienste, Kern und produktive Berechtigungen behalten ihre bisherigen Grenzen. Die dauerhafte Modellstrukturfreigabe gilt für implementierte begrenzte Strukturkandidaten; Kontakte, Uploads und produktive Quellcodeinstallation brauchen weiterhin eigene Freigaben.

## Weiterhin offen

- Allgemeine zuverlässige Sprache, Programmierung, wissenschaftliche Urteilskraft und langfristige autonome Selbstverbesserung sind nicht erreicht.
- Mehr Weltarten, längere erlernte Planung, allgemeine Wahrnehmung und Handlungsschnittstellen erfordern weitere Entwicklung. Ein größerer Generator allein schafft diese Fähigkeiten nicht.
- Eine automatische Übernahme des Labormodells mit Nachweis gegen Vergessen aller bisherigen Fähigkeiten fehlt.
- PC-weiter Malware-/Hackerschutz, beliebige Gerätefernsteuerung und allgemeine Kontaktkanäle sind nicht implementiert.
- Getrennte Konten, systemd-Isolation, Rechte, physische GUI und Sensoren müssen auf dem Zielgerät installiert und geprüft werden. Hier wurde keine Rootinstallation auf dem Besitzerrechner ausgeführt.

Die detaillierte bisherige Abnahme bleibt in [ABNAHME-v04.md](ABNAHME-v04.md) als historischer Stand erhalten. Das Weltlabor ist ein weiterer ausführbarer Forschungsbaustein, keine fertig nachgewiesene universelle Lernarchitektur.
