# Architektur 0.7.0

## Ein gemeinsames trainierbares Modell

`textbrain.py` implementiert Tokenisierung in UTF-8-Bytes, kausale Mehrkopfaufmerksamkeit, Vor-Normalisierung, Residualpfade, Feedforward-Schichten, Ausgabeverteilung und sämtliche Gradienten selbst in NumPy. Der Anfangsstand verwendet Breite 32, vier Köpfe, eine Schicht, Kontext 128 und 259 Tokens. Adam speichert Momente und Schrittalter pro Parameter; eingefrorene Parameter erhalten keine versteckten Updates. Gewichte werden ohne Pickle gespeichert und auf Form, Größe und endliche Werte geprüft.

Das ist unsere Implementierung bekannter Algorithmen, keine Erfindung des Transformers oder Adam: [Attention Is All You Need](https://arxiv.org/abs/1706.03762), [Adam](https://arxiv.org/abs/1412.6980). Es werden keine vortrainierten Gewichte eingebunden. Der alte MLP-Code bleibt für historische Regressionstests erhalten; er ist nicht mehr das aktive Gesprächsmodell.

Fachadapter sind kleine zusätzliche Matrizen am gemeinsamen Kern. Sie besitzen keine unabhängigen Sprachmodelle. Das Routing basiert auf TF-IDF über freigegebene Trainingsfragen und ist ausdrücklich keine gelernte allgemeine Aufgabenanalyse. Neue Fachnamen werden aus belegten Lehrdaten vorgeschlagen, nicht durch bloßes Umbenennen als erlernte Kompetenz ausgegeben.

## Daten und Übernahme

Eigene kleine Lehrdaten umfassen Mathematik, Physik, Programmierung, Sprache, Logik und Forschung. Fragen sind in verwandte Familien eingeordnet, deren Hash den Train-/Validation-/Sealed-Split festlegt. Widersprüchliche Familienzuordnung derselben Frage wird zurückgewiesen. Nur Antwortbytes gehen in den Trainingsverlust ein. Quellen- und Chatgedächtnis sind nicht automatisch Trainingswahrheit.

Kandidaten müssen den mittleren Antwortverlust verbessern, dürfen die exakte Generationsprüfung nicht verschlechtern und müssen feste fachweise Vergleichsaufgaben bestehen. Das schützt begrenzt vor Vergessen; es beweist keine allgemeine Verbesserung. Häufig verwendete Validation ist kein dauerhaft unbekannter Abschlusstest. Auch wiederholte menschliche Optimierung anhand des Sealed-Audits kann dessen Unabhängigkeit entwerten.

Neue Adapter trainieren zunächst bei eingefrorenem gemeinsamem Kern. Weitere Schichten starten als identitätserhaltende Residualergänzung und müssen dieselben Prüfungen durchlaufen. Ein Plateau erzeugt einen Vorschlag, der bei aktiver Dauerfreigabe automatisch zum Kandidaten werden kann. Eine geschützte dauerhafte Besitzerfreigabe erlaubt jetzt die vorhandenen Strukturkandidaten ohne erneute Codeeingabe. Modell- und Datenhash binden weiterhin jeden einzelnen Vorschlag. Die Decoderbudgets erlauben höchstens sechs Schichten. Wird die Dauerfreigabe widerrufen, gilt wieder der Einmalmodus. Nach Freigabe dürfen die zugrunde liegenden Daten nicht stillschweigend erweitert werden. Ein deterministischer Lehrer erweitert Aufgaben bis Curriculumstufe acht. Das ist begrenzte Anpassung, keine beliebige autonome Architekturentwicklung oder wissenschaftliche Entdeckung.

Checkpoints enthalten Gewichte, Optimizer und Strukturmetadaten. Atomare Zeiger, Hashprüfung und vorheriger Stand erlauben Wiederherstellung. Schäden führen zur Pause. Die Datei `aufgaben.json` enthält tatsächliche Lösungsversuche und deren Bewertung; keine Sealed-Lösungen. Chatgedächtnis nutzt SQLite WAL/NORMAL, Freigaben FULL. Bei Stromausfall können jüngste normale Chatereignisse fehlen.

## Unabhängige Sicherheitsgrenzen

| Teil | Zuständigkeit |
|---|---|
| OneBrain | Modell, Werkzeuge, Lernkandidaten; keine eigene Netzwerkberechtigung im Systembetrieb |
| Kern | Versioniertes Identitäts-/Wertemanifest; christliche Grundorientierung als Konfiguration, kein Bewusstseinsnachweis |
| SÜU | Eigenständige periodische Integritätsüberwachung von Code und Referenzen |
| USD | Konkrete Aktionen, Freigabejournal, HTTPS-Broker, Quarantäne, unabhängige Sandbox |
| Besitzeroberfläche | Öffentliche Recherche ausdrücklich direkt beim USD beauftragen |
| Administrator | Separater authentisierter Freigabedialog und enger Wartungsworker |

Die Systeminstallation trennt Konten und Dateirechte. Unix-IPC prüft `SO_PEERCRED`; Rollenfelder im JSON erteilen keine Rechte. Die Demo mit gleicher UID bietet diese Trennung nicht. Ein kompromittierter Hostadministrator kann auch Referenzen austauschen und liegt außerhalb der Schutzgarantie. Hashmanifest und mitgelieferte Prüfsummen sind keine Herstellersignatur.

Der USD zeigt Parameter, Ziele, Daten und Wirkung. Ja erzeugt einen fünf Minuten lang an Aktion, Sitzung und Digest gebundenen Code. Nein, Timeout oder drei falsche Versuche lehnen ab. Codes werden atomar vor Ausführung verbraucht, nie dem Modell übergeben. Eine Ablehnung darf nicht durch anderen Anbieter oder eine andere URL umgangen werden. Der Besitzer kann jederzeit stoppen oder löschen; keine versteckte Wiederherstellung oder Selbstverbreitung.

Downloads bleiben in Quarantäne; es gibt keinen zuverlässigen universellen Malwaredetektor. Upload/Kontakt sind enge HTTPS-POST-Aktionen an zuvor erlaubte Hosts mit sichtbarem Inhalt. Keine integrierte allgemeine Geräteübernahme. Ein genehmigter Test erlaubt keine Angriffe auf fremde Systeme oder vermeintliche Verursacher.

Öffentliche Recherche benötigt ein kurzlebiges, vom Besitzerkanal ausgestelltes Ticket. Das Modell darf nur die ursprüngliche sichtbare Anfrage und tatsächlich gelesene öffentliche Quelllinks verwenden; keine zusätzlichen privaten URL-Parameter. Jede Verbindung prüft öffentliche Zieladressen, DNS-Pinning, TLS und Weiterleitungen. Es gibt keine Cookies, Logins, Skriptausführung oder PDF-Unterstützung. Suchwörter und IP gelangen technisch an den Suchanbieter. Webinhalte bleiben untrusted Daten; Themenfilter und ein enger Personenextraktor sind kein allgemeiner Wahrheitsprüfer.

## Eigener Code und Selbstschutzlabor

Generierte Programme laufen ausschließlich in bubblewrap/prlimit: keine Netzwerkverbindung, kein Home oder Schlüsselverzeichnis, begrenzte Zeit, RAM, Dateien und Ausgabe. Der geschützte Prüfer bewertet feste Aufgaben mit frischen Eingaben außerhalb des Kandidatenprozesses. Installation einer Erweiterung benötigt trotzdem eine konkrete Freigabe; auch installierte Erweiterungen laufen weiter isoliert.

Änderbare eigene Module: `app`, `chat`, `textbrain`, `textlearning`, `corpus`, `domains`, `curriculum`, `experience`. Ein geschützter Tester führt Ausgangscode und Kandidat in getrennten Sandboxes aus und vergleicht unter anderem numerische Modell-API und Kausalität. Diese begrenzten Tests beweisen keine vollständige Korrektheit und sind kein Ersatz für Quellcodeprüfung durch den Administrator. USD, SÜU, IPC, Sandbox, Freigaben, Besitzeroberfläche, Root-Einstieg und Prüfcode sind davon ausgeschlossen. Insbesondere importiert der USD keinen veränderlichen Modellcode zur Datenfreigabe.

Nach bestätigter Wartung prüft ein enger Rootworker eine einmalige HMAC-Quittung, stoppt alle drei Dienste, sichert Altdatei und Manifest und installiert ausschließlich den benannten Pfad. Er startet nicht automatisch neu. Keine generische Root-Shell oder beliebige System-Selbstmodifikation.

Im Sicherheitslabor trainiert eine Kopie unseres Transformers einen eigenen Angriffsadapter, während ein separater logistischer Schutzsensor dieselben synthetischen Protokolle erhält. Geprüft werden unter anderem Replay, falsche Sitzung und Testpfadzugriff. Die Produktionsdurchsetzung bleibt unverändert. Das ist ein echtes isoliertes Lernexperiment mit synthetischen Fällen, kein PC-weites IDS, Antivirus oder Beweis gegen reale Hacker.

## Dauerfreigabe und Entfernen · 0.7.0

Die geschützte Policy enthält `allow_autonomous_structure` als booleschen Wert. In dieser Auslieferung ist er auf ausdrücklichen Besitzerwunsch `true`. Der USD prüft vor jedem Strukturversuch seinen unabhängigen Integritätsstatus und die Reichweite des Vorschlags. Ein Plateau oder neue freigegebene Fachdaten können damit einen Kandidaten automatisch auslösen. Dauerhaft bedeutet ohne Zeitablauf und über Neustarts hinweg, aber weiterhin vom Besitzer widerrufbar. Es ist keine allgemeine Root-, Netzwerk- oder Quellcodefreigabe.

`remove` entfernt einen benannten Fachadapter samt Gewichten, Optimizerzuständen und betroffenen Routen aus dem Kandidaten. `prune` entfernt die letzte zusätzliche Transformer-Schicht; mindestens eine bleibt erhalten. Alte Modellstände/Backups werden nicht als sichere Datenlöschung behandelt. Das Entfernen eines Fachadapters löscht nicht garantiert das entsprechende Wissen aus den gemeinsamen Gewichten. Auch Trainingsbeispiele bleiben zunächst im Korpus; daraus kann später erneut ein Fach vorgeschlagen werden.

Verkleinerte Kandidaten dürfen bei vergleichbarer gemessener Leistung übernommen werden: Verlust höchstens +0,005, übrige Vergessens- und exakte Antwortprüfung unverändert. Größere Kandidaten benötigen weiterhin eine Verbesserung. Das ist begrenzte Modellkompression, kein Beweis, dass entfernter Code oder Wissen in jeder zukünftigen Aufgabe entbehrlich ist.

## Lernakte und zielgerichtete Wiederholung · 0.4

`experience.py` ergänzt additive SQLite-Tabellen für Nutzeraufgaben und einzelne Lösungsversuche. Maximal 500 Aufgaben und 20 Versuche je Aufgabe, beschränkte Textgrößen und ein festes Exportziel begrenzen das Wachstum. Archivierung behält die Historie; erneutes Eintragen derselben normalisierten Frage reaktiviert sie. Der Export erfolgt bei expliziter Aufgabenverwaltung, Übungsprüfung und geordnetem App-Abschluss. Die Datenbank enthält die jeweils neuesten Versuche; die JSON-Datei kann während laufender Chats bis zum nächsten Export älter sein.

Ein Versuch enthält tatsächlichen Modelltext, Modell-SHA, Updates, Referenzrevision und Ergebnis. Unbekannte Antworten und Nutzer-Lehrvorschläge erhalten keine Erfolgsgutschrift. Verifizierbare Rechneraufgaben verwenden den geschützten exakten Rechner als Referenz, nicht als Lösungswerkzeug des Modells. Andere Aufgaben verwenden nur aktive freigegebene, nicht versiegelte Lehrreferenzen; Bewertung ist bisher exakter Textvergleich. Keine allgemeine semantische Wahrheitsprüfung. Abgebrochene Generierungen werden nicht als vollständige Versuche gezählt. Es gibt maximal acht Aufgaben je expliziter Prüfung und ein Zeitbudget pro Antwort.

Lehrvorschläge bleiben von aktiven Referenzen getrennt. Bei Korrektur einer alten Antwort wird der Vorschlag nicht durch die alte Quelle überschrieben. Widersprüchliche aktive Quellen verhindern den vereinfachten Lehrdatenantrag. Der Nutzer muss die alte USD-Datenfreigabe widerrufen oder die Quellen anderweitig berichtigen. Nach Neustart und Datenänderung werden gespeicherte Zusatzreferenzen zunächst ungeprüft; nur erneutes Laden aktiver USD-Daten bindet sie wieder. Bereits gelernte Einflüsse werden durch Widerruf nicht automatisch aus Gewichten entfernt.

Der Lehrdatenweg erzeugt nur einen vollständigen Antrag mit Herkunft, Aufgabenfamilien und Antworten. USD prüft ihn mit eigener geschützter Validierung und verlangt den unabhängigen Administratordialog. Erst danach lädt die App diese Daten über den USD in den gemeinsamen Korpus. Aufgaben aus versiegelten Familien werden aus diesem Export ausgeschlossen. Das ist ein überprüfbarer Weg für neues Lehrmaterial, keine automatische Umwandlung von Webtext in Wahrheit.

Geprüfte Nutzerfehler erhöhen die Priorität eines bereits messbaren Fachs. Ein Trainingsbatch enthält bei verfügbarem Fokus und anderen Fächern zwei Fokusbeispiele und zwei Beispiele anderer Fächer. Adaptertraining kann weiterhin den gemeinsamen Kern einfrieren und nur Beispiele des Adapters verwenden. Alle Stichproben stammen ausschließlich aus dem Trainingssplit. Kandidatenübernahme verwendet weiterhin die separaten Leistungs-/Vergessensprüfungen; die bekannten Nutzerübungen ersetzen diese Prüfung nicht.

Die neue Gedächtnissuche durchsucht höchstens die letzten 1000 Notizen nach Wörtern und gibt Status und Quelle zurück. Das ist eine begrenzte lexikalische Suche, kein semantisches Weltmodell und keine erneute Wahrheitsprüfung.


## Gemeinsames Weltlabor · 0.5

`worlds.py` enthält den geschützten Textweltgenerator, topologischen Datensplit und die Referenzphysik. `worldlab.py` verbindet den bestehenden Transformer mit Aktionslernen, Folgezustandsvorhersage, begrenzter Vorausschau und Schichtvergleichen. Pro Batch werden zwei Weltaufgaben und zwei andere Lehrbeispiele verwendet. Kandidaten haben eigene fortsetzbare Checkpoints und Berichte; der aktive Chatmodellstand wird nicht ersetzt. Details und Grenzen: [WELTLABOR.md](WELTLABOR.md).


## Ausbau 0.6

`planning.py` sucht budgetiert über gelernte Folgezustände, `episodes.py` speichert und prüft ausgeführte Weltübergänge. Validierungs-/versiegelte Episoden liefern keine Replay-Lehrdaten. `transfer.py` prüft Gewichte gleicher Struktur auf frischen Validierungswelten und dem unveränderten Hauptkorpus. Nur bei Fortschritt und bestandenen Erhaltungsgrenzen folgt ein atomarer Hauptcheckpoint. Der Start wird mit normalem Training und Datenaktualisierung über eine gemeinsame Sperre koordiniert. Dies ist Qualitätssicherung innerhalb des Modellprozesses, keine zusätzliche Sicherheitsdienstgrenze.


## Ausbau 0.7

`worldmodel.py` verwendet dieselben Textgewichte zur schemabeschränkten Zustandsgenerierung und ergänzt ein lokales Erfahrungszählmodell. `skills.py` sammelt geprüfte Teilfolgen aus mehreren Trainingskarten. Der adaptive Planer kombiniert diese Quellen ohne Referenzphysik bei der Aktionswahl. Das ist ein hybrider Entwurf, kein vollständig gemeinsam differenzierbares Universalmodell. Erfahrungen und Teilfolgen werden gemeinsam mit dem Kandidaten über einen zusätzlichen SHA-256-gebundenen JSON-Checkpoint gespeichert. Die geschützten Referenz-/Sicherheitsmodule wurden gegenüber 0.6 nicht geändert; nur die bestehende Liste bearbeitbarer Modellmodule enthält die zwei neuen Lernmodule.
