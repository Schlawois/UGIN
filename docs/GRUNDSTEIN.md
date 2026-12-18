# Verbindlicher Umfang des Grundsteins · 0.7.0

Die gewünschte Vision lautet: ein eigenes System, das fortlaufend Wissen und Fähigkeiten lernt, Fachgebiete selbst organisiert und mit Besitzerfreigabe seine eigene Struktur und Software verbessert. Kern, SÜU, USD und Selbstschutz dürfen dabei nicht vom Modell umgeschrieben werden. Dieses Dokument unterscheidet technische Voraussetzungen von nachgewiesenen Fähigkeiten.

| Anforderung | Tatsächlicher Stand | Was noch nötig ist |
|---|---|---|
| Eigene Gewichte und eigenes Training | Eigener kleiner NumPy-Transformer; keine fremden Gewichte | Umfangreiche geeignete Daten und Rechenressourcen |
| Gemeinsame vernetzte Fachstruktur | Gemeinsamer Transformer mit Fachadaptern | Positiver fachübergreifender Transfer muss jeweils gemessen werden |
| Neue Fachbereiche | Datenbasierte Vorschläge, freigegebene Beispiele, geprüfte Adapter | Eigenständiges Erschließen und Verifizieren unbekannter Fachgebiete ist ungelöst |
| Dynamische Struktur | Schichtaufbau/-abbau, Adapter, Merge/Split/Disable/Restore/Remove als konkrete Kandidaten | Keine beliebige automatische Suche über alle denkbaren Architekturen |
| Erst Besitzerfreigabe | Geschützte dauerhafte Strukturfreigabe; nach Widerruf wieder Einmalcode; exakter Modell-/Datenstand | Geschützte Zielinstallation muss auf dem Rechner abgenommen werden |
| Eigene Software ändern | Ausgewählte Modellmodule nach Sandboxprüfung und Rootfreigabe | Kein Nachweis der vollständigen Sicherheit beliebigen neuen Codes |
| Dauerhaftes Lernen | Unterbrechbarer Lernkreis, Rückmeldung, Curriculum, Checkpoints | Bei Hitze, Stopp, fehlender Freigabe oder ausbleibendem Fortschritt pausiert er |
| Fehler und Fortschritt | Tatsächliche Nutzerantworten, Referenzrevisionen und Prüfungen gespeichert | Unabhängige neue Prüfaufgaben bleiben nötig; Loss ist keine Intelligenzquote |
| Wissen sammeln | Durchsuchbares lokales Gedächtnis, explizite öffentliche Recherche, Quellenangaben und unabhängiger Lehrdatenfreigabeweg | Allgemeine Wahrheitsprüfung und automatische vertrauenswürdige Lehrdatenerstellung fehlen |
| Selbstschutz | Integritätsdienst, Aktionsdurchsetzung, Quarantäne, synthetisches Lernlabor | Kein vollständiges IDS/Antivirus oder PC-weiter KI-Schutz |
| Allgemeine Fähigkeiten | Textschnittstelle, begrenzte Modellgenerierung, Rechner/Logik, Codeexperimente | Bild-/Audio-/Videoverständnis, Robotik, universelle Gerätesteuerung usw. fehlen |
| Geschützter Kern | Unveränderlich für Modellidentität; christliche Grundorientierung als Manifest | Kein Beweis für Bewusstsein, Charaktertreue oder menschlichen Glauben |

## Was Training verändern kann

Training verändert Parameter in einer vorhandenen Architektur anhand eines Lernsignals. Es ergänzt nicht von allein fehlende Sensoren, Ausgabekanäle, Geräterechtetreiber, geeignete Referenzdaten oder einen wissenschaftlichen Nachweis allgemeiner Intelligenz. Generierter Code kann zusätzliche Schnittstellen vorschlagen, muss aber entwickelt, geprüft und im vorgesehenen Umfang freigegeben werden.

Darum lautet die Abnahme ausdrücklich nicht „nur noch trainieren, dann kann es sicher alles“. Diese Forderung ist weder für diese Software noch durch unbegrenzte Entwicklungszeit seriös garantierbar. Eine erweiterbare Forschungsplattform ist ein praktischer Anfang; weitere Softwareentwicklung und Forschung bleiben notwendig.

## Berechtigungen

Normales Gewichtstraining ist von Strukturänderung getrennt. Für die vorhandenen Modellstrukturfunktionen gilt auf Besitzerwunsch eine dauerhafte, widerrufbare Freigabe. Neue Schichten, Adapter und Fachänderungen brauchen deshalb nicht jedes Mal einen neuen Code. Nach Widerruf gilt wieder die konkrete einmalige USD-Freigabe. Die Freigabe bindet Änderung, Gewichte einschließlich Optimizerzustand und alle Datensplits. Der konkrete Vorschlag bleibt an den Ausgangsstand gebunden. Im Einmalmodus werden zusätzlich Ablauf, Ablehnung und Wiederholung geprüft. Sie erlaubt keine Netzwerknutzung oder Quellcodeinstallation. Diese Aktionen besitzen eigene Freigaben.

Kernänderungen kann OneBrain nicht beantragen. Nur der separat authentisierte Administrator darf eine neue Kernversion im Wartungsprozess installieren. USD/SÜU/Selbstschutz und die für ihre Durchsetzung nötige Infrastruktur gehören nicht zu den veränderlichen Modellmodulen. Gegen bereits kompromittierten Hostadministrator oder bewusst genehmigten schädlichen Modellcode gibt es keine absolute Garantie. Die Modellstruktur selbst liegt im unprivilegierten Modellprozess; die Freigabedisziplin dieses Prozesses ist keine formale Sandbox gegen seine eigene vollständige Kompromittierung.

## Trainingsstand dieser Auslieferung

Der mitgelieferte Modellstand wurde gegenüber 0.2 nicht weitertrainiert. Funktions- und Integrationstests verwenden ausschließlich weggeworfene temporäre Modellkopien; deren Updates werden nicht in das ausgelieferte Modell übernommen. Seine bekannte geringe Sprachleistung bleibt deshalb unverändert. Zunächst steht die Abnahme der Plattform an.

## Neue Verbindung in 0.4

Eine reale Nutzeraufgabe kann jetzt über Lösungsversuche, geprüfte Referenzen, unabhängige Datenfreigabe, gemeinsame Trainingsdaten und gezielte Wiederholung in den Lernkreis gelangen. Das schließt eine wichtige Softwarelücke. Es löst nicht die Forschungsfrage allgemeiner Lernfähigkeit. Ein allgemeiner autonomer Projektplaner, zuverlässiges Sprachverständnis, umfassende wissenschaftliche Quellenprüfung und universelle Handlungs-/Wahrnehmungsschnittstellen sind weiterhin nicht implementiert.


## Ergänzung 0.5: verbundenes Weltlabor

Das neue [Weltlabor](WELTLABOR.md) verbindet eigene begrenzte Welten, Mini-Sprache, gelernte Zustandsvorhersage, kurze Planung und Architekturvergleiche. Große allgemeine Weltmodelle und zuverlässiges Sprachverständnis sind weiterhin offen. Das Labor trainiert fortsetzbare Kopien und prüft neue Kartentopologien sowie ungeübte Zielkombinationen. In 0.5 wurden diese Kopien noch nicht übernommen. Ab 0.6 gibt es eine gesonderte Prüfung für Gewichtstransfer gleicher Struktur; [Grenzen und Abnahme](AUSBAU-06.md).


## Veränderbarkeit ab 0.7

Lernfunktionen dürfen sich innerhalb des geschützten Rahmens verändern. Neue lokale Erfahrungsmodelle und Teilfolgen können wachsen, begrenzt, abgeschaltet und zurückgesetzt werden. Die Textgewichte unterstützen zusätzlich strukturierte Zustandsschemata. Diese Funktionen erhöhen keine Hostrechte und verändern Kern, SÜU, USD oder Selbstschutz nicht. [Dynamik und Grenzen](DYNAMIK.md). Lange allgemeine Textkontexte und ein einheitlich trainierter allgemeiner Gedächtnisabruf sind weiterhin offen.
