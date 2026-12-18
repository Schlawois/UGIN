# Von geprüftem Forschungscode zum unabhängigen USD-Antrag

`ugin.codeflow` verbindet einen gespeicherten ResearchLab-Solver mit dem echten
Codevergleich und der bestehenden USD-Freigabe für neue Erweiterungen. Es führt
keine Administratorbestätigung aus, wendet keine Wartungsfreigabe an und importiert
den Kandidaten nicht in einen Hostprozess.

## Besitzerprofil und unveränderte Quellen

Der Besitzer ordnet einem Vorschlag ausdrücklich Folgendes zu:

- eine vorhandene Referenzimplementierung `solve(input)`;
- eine externe ResearchLab-Referenzdatei mit positiven und negativen Antworten;
- eines der bestehenden USD-Testtickets `addition`, `multiplication`, `sort` oder
  `logic_and`;
- einen neuen Erweiterungsnamen und das Vergleichskriterium.

Der Vorschlag muss bereits einen erfolgreichen ResearchLab-Review gegen genau
jene Referenzdatei besitzen. Proposal- und Referenzprüfsummen müssen passen;
Solverfehler und Fehlentscheidungen des vorgeschlagenen Prüfers sind unzulässig.
Codeflow kontrolliert zusätzlich die Referenzantworten anhand der gewählten
Ticketsemantik. Eine passend klingende Fachbezeichnung ersetzt diese Bindung nicht.

Die begrenzte Ticketzuordnung unterstützt Listen ganzer Zahlen für Addition und
Sortierung, genau zwei ganze Zahlen für Multiplikation und Boolesche Listen für
`logic_and`. Die frische USD-Prüfung testet beim Logikticket Boolesche Paare. Für
andere Forschungsgebiete muss eine passende unabhängige Prüfstrecke erst
bereitgestellt werden; Codeflow erfindet dafür keine Freigabe.

```bash
python -m ugin.codeflow prepare \
  --root /home/benutzer/UGIN-Labor/codeflows/VORSCHLAG \
  --research-root /home/benutzer/UGIN-Labor/forschung \
  --proposal-id VORSCHLAGSKENNUNG \
  --baseline /home/benutzer/UGIN-Labor/additionsreferenz.py \
  --suite /home/benutzer/UGIN-Labor/additionsreferenz.json \
  --ticket addition

python -m ugin.codeflow advance \
  --root /home/benutzer/UGIN-Labor/codeflows/VORSCHLAG \
  --socket /run/ugin-usd/api.sock
```

Der neue Ordner speichert schreibgeschützte Kopien des vollständigen Vorschlags,
des unveränderten Solvers, der Referenzimplementierung, der externen Fälle und des
Forschungsreviews. Das Profil bindet deren SHA-256-Prüfsummen. Spätere Änderungen
an diesen Kopien oder bereits verwendeten Prüfberichten stoppen den Ablauf.
Die Quelldatei wird zwischen Vergleich, USD-Prüfung und Antrag nicht umgeschrieben.
Die Dateirechte ergänzen die Trennung der Prozesse; sie sind keine Abwehr gegen
den Besitzer oder einen Administrator mit Schreibrechten auf den gesamten Ordner.

## Vergleich, zusätzliche Prüfung und Antrag

Standardmäßig verlangt Codeflow das vollständige Kriterium von
[Codevergleich 0.19](CODEVERGLEICH-019.md): richtige Antworten und tatsächlich
beobachteter Laufzeitgewinn. Der Besitzer kann für eine neue funktionale
Erweiterung ausdrücklich `--allow-correct-without-speed-gain` wählen. Dann bleibt
korrekte Beantwortung sämtlicher Fälle verpflichtend, ein Geschwindigkeitsgewinn
wird dadurch weder vorausgesetzt noch behauptet.

`advance` kann in einem Aufruf folgende Schritte erledigen:

1. Den tatsächlichen isolierten Korrektheits-/Laufzeitvergleich ausführen.
2. Die identischen Solverbytes über `experiment.run` an USD geben. USD erzeugt
   neue zufällige Testeingaben für das ausgewählte Ticket und prüft die Antworten
   unabhängig vom Kandidaten. Das ist eine zusätzliche Prüfung über die bereits
   verwendete externe Referenz hinaus.
3. Bei bestandener Prüfung genau einen `code.install`-Antrag mit Quellenhash,
   Experimentkennung und Zielname stellen.

`handoff.json` verbindet lokal Profil-, Quellen-, Vergleichs-, Experiment- und
Antragsprüfsummen. Die bestehende USD-Schnittstelle erhält ausschließlich ihre
vorgesehenen Felder; der zusätzliche lokale Bericht ist keine neue Autorität und
ersetzt weder USD-Prüfung noch Besitzerentscheidung. Die OS-Identität des
Koordinators muss bereits zum bestehenden USD-Antragstellerkanal berechtigt sein.
Codeflow verändert keine Konten oder Zugriffsrechte.

## Dauerhafter Zustand und Wiederaufnahme

Weitere `advance`-Aufrufe lesen den Status desselben Antrags. Der USD-Endpunkt
bleibt für einen Ablauf gebunden. Wesentliche Zustände sind:

| Zustand | Bedeutung |
| --- | --- |
| `prepared` | Feste Eingangskopien vorhanden; noch keine Prüfung oder Freigabe. |
| `pending` | Genau ein USD-Antrag wartet auf die unabhängige Entscheidung. |
| `rejected` | Vergleich, frische USD-Prüfung, Besitzerentscheidung oder Zeitablauf lehnt ab. Kein Ersatzantrag. |
| `awaiting_admin_apply` | Besitzerfreigabe vorhanden; der bestehende administrative Wartungsschritt steht aus. |
| `applied` | USD meldet die administrative Anwendung als `angewendet`. |
| `needs_inspection` | Integritätsfehler, unbekannter Zustand oder unklarer Ausgang; keine automatische Wiederholung. |

```bash
python -m ugin.codeflow status --root /home/benutzer/UGIN-Labor/codeflows/VORSCHLAG
```

Vor jeder mutierenden RPC-Anfrage wird der Zustand dauerhaft als laufend
markiert. Geht ihre Antwort verloren, erzeugt ein Neustart weder ein neues
Experiment noch einen zweiten Antrag. Ein Absturz mitten im Vergleich wird nicht
für einen erneuten, möglicherweise günstigeren Zeitversuch verwendet. Solche
Fälle verlangen eine gezielte administrative Sichtung. Ein verlorener **lesender**
Statusabruf darf mit derselben Antragskennung wiederholt werden.

Eine Ablehnung, ein Zeitablauf und ein abgeschlossener Ablauf sind dauerhaft;
der Koordinator beantragt dafür keine Umgehung und wiederholt keine Installation.
Eine vorhandene Erweiterung wird vom bestehenden Installationsweg nicht einfach
überschrieben. Neue Versuche benötigen eine neue ausdrücklich vorbereitete
Zuordnung.

## Administrative Anwendung und tatsächliche Verwendung

Der Besitzer bestätigt den Antrag über den bestehenden unabhängigen USD-Dialog.
Die signierte Wartungsfreigabe muss danach über den bestehenden administrativen
Wartungsweg angewendet werden. Codeflow führt diesen Schritt nicht selbst aus.
Erst das von USD bestätigte administrative Ergebnis führt zu `applied`.
`ausgeführt` allein wird für diese Installationsaktion nicht als Beleg einer
angewendeten Dateiveränderung akzeptiert.

Die installierte Erweiterung bleibt über `extension.run` sandboxgebunden. Kern,
SÜU, USD, Selbstschutz und die Auswahl änderbarer Module werden nicht verändert.
Das ist eine bewusst begrenzte Verbindung für neue geprüfte Erweiterungen, keine
allgemeine Hostcode-Selbständerung und keine automatische Hauptmodellaktivierung.

Die Python-Integrationsschnittstellen lauten:

```python
prepare(root, research_root, proposal_id, baseline, suite, ticket,
        filename=None, require_gain=True)
advance(root, socket, transport=rpc)
inspect(root)  # liefert (root, state, profile), ohne RPC
```

Ein aufrufender Lernkoordinator verwendet einen stabilen Ordner pro Vorschlag und
Profil. Er ruft `prepare` einmal auf und setzt denselben Ablauf anschließend mit
`advance` fort. Er erstellt für abgelehnte oder unklare Vorgänge keine neue Kopie,
um deren terminalen Zustand zu umgehen.

Die Regressionstests verwenden ausdrücklich handgeschriebene Testsolver mit
entsprechender Herkunft. Sie führen echte ResearchLab- und Codevergleichs-
Sandboxes sowie eine echte temporäre USD-Instanz aus. Ein positiver Test bestätigt
die Freigabe und wendet die signierte Freigabe ausschließlich in einer temporären
Testinstallation an. Die produktive Journalbesitzprüfung mit getrennten
Betriebssystemkonten wird dadurch nicht behauptet.
