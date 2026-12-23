# Lokales Lernen starten, unterbrechen und fortsetzen

Der Einstieg `train.sh` steuert den vorhandenen Linux-Lehrplan
`ugin.learningplan`. Dieser erzeugt Trainingsdaten, führt begrenzte
Trainingsrunden aus, bewertet sie auf dem Validierungssplit, speichert
Lernbeobachtungen und übernimmt den letzten Laborkandidaten als
Gewichtsausgangspunkt der nächsten Runde. Der Ablauf aktiviert kein
Hauptmodell und erteilt keine USD-Rechte.

## Einmalige Vorbereitung

Alle folgenden Befehle werden im entpackten Projektordner ausgeführt.
Eine vorhandene Trainingsumgebung lässt sich ohne Installation auswählen:

```bash
./setup-training.sh --reuse /absoluter/pfad/zur/umgebung/bin/python
```

Alternativ richtet `./setup-training.sh --cpu` eine lokale CPU-Umgebung ein.
`./setup-training.sh --cuda` richtet die im Skript festgelegte
PyTorch-/CUDA-Umgebung ein. Diese beiden Aufrufe laden Abhängigkeiten aus
dem Internet. Sie installieren keinen Grafiktreiber und starten kein
Training. Die passende Python-Datei wird in `.training-python` vermerkt.
Eine vorhandene CUDA-Umgebung setzt zusätzlich einen funktionierenden
Treiber und eine dafür unterstützte GPU voraus.

`UGIN_TRAINING_PYTHON` kann die ausgewählte Python-Datei für einen Aufruf
überschreiben. Mit `UGIN_LEARNING_HOME` wird ein anderer Datenordner gewählt;
standardmäßig liegt er unter `UGINDATA/learning` im Projektordner. Für alle
späteren Steuerbefehle muss derselbe Datenordner verwendet werden.

```bash
export UGIN_LEARNING_HOME="/absoluter/pfad/zu/UGIN-Lerndaten"
./train.sh init --rounds 8 --steps 100 --max-level 8 --device cpu
```

`init` benötigt einen neuen Ordner. Es schreibt den Plan und die
Modellkonfiguration, startet jedoch keinen Trainer. `--device cuda` wählt
ausdrücklich die GPU; bei einem Fehler wird nicht still auf CPU gewechselt.
Ohne `--config` wird ein kleiner Transformer mit zwei Schichten, Breite 64
und Kontextlänge 256 vorbereitet. Eine geprüfte Graphkonfiguration kann
stattdessen über `--config /pfad/graph-config.json` gewählt werden.

Das anfängliche Budget umfasst 1 bis 32 Runden mit jeweils 1 bis 100.000
Schritten. `--max-level` liegt zwischen 0 und 8. Dies sind Obergrenzen des
Plans, keine Behauptung über das erreichbare Können. Im standardmäßigen
Modus `--strategy-mode controlled` kommen pro Runde zwei kurze
Strategieversuche hinzu. `--meta-steps` legt dafür 1 bis 32 Schritte pro
Versuch fest; der Standard beträgt zwei. Diese zusätzlichen Schritte
gehören zum ausdrücklich vorbereiteten Plan.

## Alltag

```bash
./train.sh start --max-seconds 3600
./train.sh status
./train.sh pause
./train.sh resume
./train.sh stop
```

| Befehl | Tatsächliche Wirkung |
| --- | --- |
| `start` | Setzt den gewünschten Zustand auf Lernen und startet den Supervisor im Hintergrund. Die zurückgegebene PID bestätigt den Prozessstart; den weiteren Zustand zeigen `status` und das Protokoll. |
| `status` | Zeigt den gespeicherten Lehrplanzustand und, falls eine Runde aktiv ist, den Trainerzustand mit Schrittzahl und verfügbaren Messwerten. |
| `pause` | Fordert eine Pause an. Der Trainer reagiert an einer sicheren Schrittgrenze und speichert seinen Stand; der Supervisor bleibt vorhanden. |
| `resume` | Setzt den gewünschten Zustand wieder auf Lernen. Es startet keinen bereits beendeten Supervisor neu. |
| `stop` | Fordert das kontrollierte Beenden an. Der letzte Checkpoint und die Rundendaten bleiben erhalten. Der Vorgang kann bis zur nächsten sicheren Grenze und Bereinigung dauern. |
| `run` | Führt den Supervisor im Vordergrund mit dem bereits gespeicherten Steuerzustand aus. Es setzt den Zustand nicht selbst auf Lernen. |
| `extend --rounds N` | Erweitert bei gestopptem Supervisor das Rundengesamtbudget um 1 bis 32 Runden. Es startet kein Training. |
| `upgrade` | Stellt bei gestopptem Supervisor einen alten Plan (Version 1) auf echte Lernrunden um (Version 2, siehe unten). Startet kein Rundentraining. |
| `grow --layers N --width B` | Lässt bei gestopptem Supervisor das Modell wachsen (siehe „Wachstum“ unten). Startet kein Rundentraining. |
| `chat` | Bietet die jüngsten angenommenen Modelle dem Chat an; übernommen wird je Fach nur, was die Übernahmeprüfung besteht ([FACHEXPERTEN-023.md](FACHEXPERTEN-023.md)). |
| `experts` | Schaltet bei gestopptem Supervisor die Fach-Experten ein: Auf jede Runde des Kerns folgt eine Runde eines Experten ([FACHEXPERTEN-023.md](FACHEXPERTEN-023.md)). |

Nach einem Stop oder abgelaufenen Zeitbudget startet
`./train.sh start --max-seconds 3600` den Supervisor wieder. Eine vorhandene
Runde wird aus ihrem Checkpoint fortgesetzt. Innerhalb einer Runde bleiben
Optimierer und Zufallszustände erhalten. Der Beginn einer neuen Runde
übernimmt die bisherigen Gewichte über ein Bundle und verwendet einen
neuen Optimierer.

Für den Vordergrundbetrieb:

```bash
./train.sh resume
./train.sh run --max-seconds 3600
```

Das Zeitbudget eines Supervisorlaufs beträgt höchstens 86.400 Sekunden.
Pausieren hebt die Rundengrenzen nicht auf. Bei erreichtem Rundengesamtbudget
lautet die Phase `budget_complete`; ein bloßes `start` autorisiert dann
keine zusätzliche Runde.

```bash
./train.sh stop
./train.sh status
./train.sh extend --rounds 4
./train.sh start --max-seconds 3600
```

`extend` verweigert die Änderung, solange ein Supervisor die
Lehrplansperre hält. Nach `stop` ist deshalb gegebenenfalls das tatsächliche
Ende abzuwarten. Die bisherigen Rundendaten bleiben erhalten. Der Plan
wird als neuer Prüfsummen-Schnappschuss abgelegt; die Verlängerung verändert
keine Modell- oder Sicherheitsrechte.

## Echte Lernrunden (Planversion 2, November 2026)

Neue Pläne und mit `upgrade` umgestellte Pläne trainieren je Runde
1500 Schritte (Batch 16 auf CUDA, 8 auf der CPU) mit eigenem Zufallsstart
(aus der Runden-ID), Aufwärmphase von einem Zehntel der Runde (höchstens
100 Schritte), Kosinus-Abfall der Lernrate auf 10 % und Durchgängen über
die ganze Trainingsmenge. Alle 100 Schritte wird auf festen, lösbaren
Validierungsaufgaben und auf gelernten Fakten exakt geprüft; der beste
Checkpoint (meiste richtige Antworten aus beidem, bei Gleichstand kleinere
NLL) wird geprüft, nicht einfach der letzte. Die Fakten zählen seit dem
10.11.2026 mit: Vorher gewann in 27 von 38 Runden ein früher Zwischenstand,
der danach fast immer durchfiel (2 von 27 angenommen). Am Rundenende wird die ganze Trainingsmenge einmal bewertet
(`train_eval` im Rundensatz).

Die nächste Runde startet nur dann von dieser Runde, wenn sie mehr lösbare
Prüfaufgaben (Validierung plus Wiederholung gelernter Fakten) löst als ihr
Ausgangsmodell, oder gleich viele bei nicht schlechterer NLL. Sonst bleibt
das bisherige Modell; die Runde steht mit `accepted: false` und den Zahlen
unter `acceptance` im Verlauf. Eine höhere Stufe gibt es, wenn in allen
sechs Fächern mindestens 8 lösbare Aufgaben zu 80 % und die gelernten Fakten
zu 80 % richtig sind und danach die versiegelte Prüfmenge dasselbe bestätigt.
Ohne Lernwunsch übt die Runde das Fach mit dem größten Anteil falsch
gelöster lösbarer Aufgaben; bei Gleichstand wechselt das Fach reihum.

Die Lernraten-Vorversuche des Modus `controlled` laufen 50 Schritte ohne
Aufwärmphase, und es gewinnt der größte NLL-Gewinn: Messungen vom
02.11.2026 zeigten, dass exakte Treffer nach so wenigen Schritten nur
Zufall sind und die Lernraten umgekehrt zu vollen Runden ordneten.

```bash
./train.sh stop
./train.sh upgrade
./train.sh start --max-seconds 3600
```

`upgrade` behält alle Plan-Schnappschüsse und den ganzen Rundenverlauf;
eine unter dem alten Plan begonnene Runde wird beiseitegelegt
(`set_aside` in `state.json`, der Ordner bleibt). Ohne `--start` trainiert
es drei Startmöglichkeiten je eine neue Runde auf den neuen Daten in
`upgrades/<id>/`: das letzte Modell (`live`), das Modell mit der bisher
kleinsten Prüf-NLL (`best`) und neue Zufallsgewichte (`fresh`). Das
trainierte Ergebnis mit den meisten gelösten Prüfaufgaben wird Startmodell
(`starts/`, im Plan mit Prüfsumme). `--start live|best|fresh` überspringt
die Messung. Das kann je nach Gerät eine Stunde dauern.

## Wachstum (Entscheidung 17)

```bash
./dauerbetrieb.sh stop
./train.sh grow --layers 8 --width 384
./dauerbetrieb.sh start
```

`grow` macht aus dem letzten angenommenen Modell ein größeres mit denselben
Antworten: Neue Schichten und neue Breite schreiben anfangs nichts in den
Datenstrom, also geht nichts Gelerntes verloren. Die Breite wächst nur in
ganzen Köpfen (Kopfbreite bleibt), Kontext und Aufbau bleiben. Die Grenze
ist 8 Schichten bei Breite 384 (15,4 Mio. Gewichte): Das trainiert die
GTX 950M noch, gemessen mit 1,0 GB Grafikspeicher und etwa 1 s je Schritt,
eine Runde dauert damit rund 40 Minuten statt 3.

Wie bei `upgrade` entsteht eine neue Planversion: Alle Plan-Schnappschüsse
und der ganze Rundenverlauf bleiben, eine begonnene Runde wird
beiseitegelegt, das gewachsene Modell liegt mit Prüfsumme unter `starts/`.
Die Modellbeschreibung jeder Planversion liegt unter `configs/`;
`config.json` ist ihr Abbild und wird nach einem Absturz daraus
wiederhergestellt. Eine Runde zählt weiterhin nur, wenn sie mehr Prüfaufgaben
löst als ihr Ausgangsmodell.

Seitdem räumt jede abgeschlossene Runde ihre Zwischenstände
(`step-*.pt`) und Startkopien weg; Modell, Berichte und Protokolle bleiben.
Ohne das bräuchte eine Runde des großen Modells etwa 4 GB. Nur der geprüfte
Zwischenstand der jüngsten angenommenen Runde bleibt: Ihn braucht die
Übernahmeprüfung für den Chat ([MODELLUEBERNAHME-012.md](MODELLUEBERNAHME-012.md)).

Der Platz bleibt begrenzt: Nur die 20 jüngsten Runden behalten ihr Modell
(62 MB), dazu immer das aktuelle Modell und das, von dem es ausging. Ältere
Modelle werden gelöscht; Rundensätze, Berichte und Protokolle aller Runden
bleiben. Das gilt für den Kern und für jeden Fach-Experten, zusammen sind
das höchstens rund 10 GB. Fehlt trotzdem Platz für die Zwischenstände einer
Runde, startet keine neue; der Status nennt dann den Grund.

Der Chat antwortet je Fach mit dem alten kleinen Modell, bis ein gelerntes
Modell die Übernahmeprüfung für dieses Fach besteht
([FACHEXPERTEN-023.md](FACHEXPERTEN-023.md)).

## Was der Lehrplan entscheidet

Die eingebauten Aufgaben umfassen Mathematik, Physik, Programmierung,
Sprache, Logik und Forschung. Der Standardmodus `controlled` vergleicht vor
einer Runde zwei Lernraten auf denselben Daten, mit denselben anfänglichen
Gewichten und demselben Zufallsstart. Solange das Startmodell unverändert
bleibt, geschieht das nur in jeder fünften Runde; die Runden dazwischen
übernehmen die letzte Wahl. Nur ein Versuch mit gemessenem
Validierungsgewinn ohne die festgelegten Regressionen kommt für die
Auswahl infrage. Wenn kein Versuch diese Anforderungen erfüllt, wird die
vorhandene Standardlernrate verwendet und genau dieser Ausgang vermerkt.
Die Gewichte der Vorversuche werden nicht in die Hauptrunde übernommen.

Der wählbare Modus `--strategy-mode adaptive` spart diese Vergleichsläufe:
Er wählt anhand bisheriger Rundenergebnisse zwischen drei vorgegebenen
Lernraten. Dieser Verlauf allein belegt keinen kontrollierten Vergleich
unter gleichen Anfangsbedingungen. In beiden Modi beeinflussen gemessene
Fehler den fachlichen Schwerpunkt der nächsten Runde.

Ein höheres Niveau wird erst gewählt, wenn die vorgegebenen
Mindestabdeckungen und Genauigkeiten aller sechs Bereiche erreicht sind.
Dies sind datenabhängige Entscheidungen innerhalb eines vorgegebenen
Lehrplans; ein kurzer Strategieversuch beweist keine allgemein überlegene
Lernmethode.

Die Berichte kennzeichnen diese Prüfung als
`validation_for_learning_strategy_selection_not_final_acceptance`.
Validierung, die zur Auswahl einer Lernstrategie verwendet wurde, ist
keine unabhängige Abschlussprüfung. Auch eine schlechtere Laborrunde kann
Ausgangspunkt einer weiteren Untersuchung bleiben; der Lehrplan setzt
sie dadurch nicht als Hauptmodell ein. Die davon getrennte Hauptmodell-
Registry verlangt ihren eigenen Prüflauf und eine ausdrückliche Übernahme.

Die Dateien im Lernordner enthalten unter anderem:

- `plan-current.json` und `plans/`: aktiver Plan und seine geprüften Schnappschüsse.
- `state.json`: abgeschlossene Runden, aktuelle Runde, Phase und Verweise auf Belege.
- `supervisor.log`: Ausgabe des im Hintergrund gestarteten Lehrplans.
- `memory.sqlite`: gespeicherte Lernbeobachtungen samt Berichtsprüfsumme.
- `rounds/`: Daten, Checkpoints, Trainerprotokolle, Auswertungen und Bundles der jeweiligen Runde.
- `rounds/<Runde>/strategies/`: im kontrollierten Modus identischer Ausgangsstand, einzelne Strategieversuche und deren Auswahlbeleg.

Für einen Rechnerwechsel zuerst stoppen und das tatsächliche Ende
abwarten, dann den vollständigen Lernordner kopieren. Die Python-Umgebung
und ihre GPU-Treiber werden auf dem Zielgerät separat eingerichtet.
Vorhandene absolute Dienst- und Checkpointpfade können dort eine Anpassung
erfordern; bloßes Kopieren ist keine automatische Geräteabnahme.

## Ressourcen und Betriebssysteme

Der lokale Supervisor und seine feste Startgrenze verwenden Linux-Funktionen:
Prozessgruppen, `/proc`, Dateisperren, CPU-Affinität und Ressourcenlimits.
Der Kontrollpfad startet ausschließlich die festgelegten Trainer- und
Prüfmodule. Eine gemeinsame Besitzersperre verhindert mehrere gleichzeitige
schwere Aufträge über diese Startgrenze.

| Ressource | Aktuelle Umsetzung und Grenze |
| --- | --- |
| CPU | Auswahl höchstens etwa der halben verfügbaren CPU-Affinität, niedrigere Priorität und Verbrauchskontrolle auf durchschnittlich 50 % der erkannten CPU-Kapazität. Kurze Spitzen sind möglich. |
| RAM | Vorababschätzung und Überwachung des Trainers auf ein Budget unter 50 % des erkannten physischen RAMs, mit Reserve für den Supervisor. CPU-Umgebungen ohne CUDA-Laufzeit erhalten zusätzlich ein virtuelles Speicherlimit. Die Abtastung ist keine Garantie gegen jede kurzzeitige Spitze. |
| GPU-Speicher | Im gesteuerten CUDA-Trainer wird der PyTorch-Allokator auf 85 % begrenzt. Andere Prozesse und CUDA-Speicher außerhalb dieses Allokators werden dadurch nicht begrenzt. |
| Temperatur | Verfügbare CPU-/GPU-Sensorwerte werden abgefragt. Ab 90 °C (seit 26.10.2026 auf Besitzerwunsch 90 °C statt 85 °C, siehe ENTSCHEIDUNGEN.md Nr. 11) wird eine Pause angefordert, bis auf höchstens 75 °C abgekühlt wurde. Fehlende Sensorwerte werden nicht als nachgewiesene Kühlung behandelt. |
| Zeit und Schritte | Begrenzter Supervisorlauf und ausdrücklich autorisiertes Rundengesamtbudget. Nachbearbeitungsaufgaben erhalten das verbleibende Gesamtzeitbudget; Pausen verlängern die Wandzeitgrenze nicht. Kontrollierte Beendigung und Aufräumen können nach der Zeitgrenze noch dauern. |

Die Begrenzungen sind Teil dieses lokalen Dienstwegs. Ein separat von Hand
gestarteter direkter `ugin.modeltrain`-Prozess erhält sie nicht automatisch.
Die Sperre schützt ebenfalls nur Aufträge, die dieselbe feste Startgrenze
benutzen. Der Monitor ersetzt keine vom Betriebssystem administrierte
systemweite Ressourcenverwaltung.

Dieser Lehrplansupervisor ist aktuell **Linux-spezifisch**. Der portable
Worker und `ugin.workercheck` besitzen einen gesonderten Windows-Weg;
die Anleitung steht in [WORKERABNAHME-019.md](WORKERABNAHME-019.md).
Ein Windows-Worker, ein zweiter physischer Rechner und dauerhafter
Produktivbetrieb müssen auf den betreffenden Geräten praktisch geprüft
werden. Die lokale Lehrplansteuerung ersetzt auch nicht die gesonderte
USD-Freigabe für echte Netzwerkaufträge.

`start` erzeugt einen Hintergrundprozess, aber keinen aktivierten
systemd-Dienst und keinen Autostart nach einem Rechnerneustart. Es wird
hier bewusst keine Unit installiert oder eingeschaltet. Nach einem
Neustart wird derselbe Plan mit `start` fortgesetzt.

## Optionale systemd-Benutzerunit vorbereiten

`ugin.serviceunit` erzeugt auf Linux eine neue Unit-Datei im ausdrücklich
gewählten Ausgabeordner. Der Generator installiert, aktiviert und startet
keinen Dienst und verändert die bestehende Lernanforderung nicht:

```bash
python -m ugin.serviceunit --project /absoluter/pfad/UGIN-OneBrain --learning-home /absoluter/pfad/UGIN-Lerndaten --python /absoluter/pfad/venv/bin/python --output /absoluter/pfad/ausgabe/ugin-learning.service
systemd-analyze verify --user --man=no /absoluter/pfad/ausgabe/ugin-learning.service
```

Projekt und Lernplan müssen bereits vorhanden sein; der Ausgabeordner muss
existieren. Die Python-Datei muss ausführbar sein. Der Generator bewahrt
den Pfad eines virtuellen Environments, ohne dessen Python-Symlink zum
Systeminterpreter aufzulösen. Zeilenumbrüche und Steuerzeichen werden
abgewiesen. Systemd-Spezifizierer und Argumente werden maskiert. Wegen der
systemd-Executable-Syntax sind Anführungszeichen, Backslashes und
Dollarzeichen im Interpreterpfad ausgeschlossen; der Projektpfad darf
keinen Doppelpunkt als `PYTHONPATH`-Trennzeichen enthalten.

Die vorbereitete Unit startet den festen Befehl `ugin.learningplan run`
mit höchstens 86.400 Sekunden Laufzeit und liest dabei die vorhandene
Besitzeranforderung. Sie enthält keinen automatischen `resume`-Befehl.
Bei gespeichertem `stop` endet der Supervisor folglich wieder, ohne zu
trainieren. Die spätere Installation im Benutzer-Systemd und ein
eventuelles Aktivieren beim Login sind gesonderte Besitzeraktionen.

Die Unit verwendet `Restart=on-failure`, zehn Sekunden Wartezeit und
höchstens drei Starts innerhalb von 300 Sekunden. Ein fester Python-
Stophelfer setzt bei normalem Stop, fehlender oder unbekannter
`SERVICE_RESULT`-Angabe die Lernanforderung auf `stop`. Bei einem bekannten
Absturzresultat bewahrt er den bestehenden Wert einschließlich `pause`
oder `stop`. Dadurch kann die Fehlerwiederherstellung eine noch vorhandene
Lernfreigabe nutzen, ohne einen ausdrücklichen Stop aufzuheben. Diese
Unterscheidung ist nötig, weil systemd `ExecStop` auch vor einem Neustart
ausführt. [systemd-Dienstsemantik](https://www.freedesktop.org/software/systemd/man/257/systemd.service.html)

Zusätzlich zu den internen Limits sind `MemoryHigh=45%`, `MemoryMax=50%`
und eine CPU-Quote von 50 % je erkanntem verfügbarem CPU-Kern vorbereitet.
Bei vier verfügbaren Kernen lautet sie `CPUQuota=200%`, weil systemd
100 % auf einen Kern bezieht. Diese Cgroup-Einstellungen betreffen den
Dienst samt seinen Nachkommen. Ihre tatsächliche Durchsetzung setzt
verfügbare CPU-/Memory-Controller und die entsprechende Delegation an den
Benutzermanager voraus. [systemd-Ressourcensteuerung](https://www.freedesktop.org/software/systemd/man/latest/systemd.resource-control.html)

Ein erfolgreicher `systemd-analyze verify`-Lauf prüft die Unit-Syntax,
keinen laufenden Benutzerdienst und keine tatsächliche Cgroup-Durchsetzung.
Diese Betriebsabnahme bleibt bis zum expliziten Einrichten und Prüfen des
Dienstes **nicht durchgeführt**. Der Generatorbericht hält das fest.


## Forschung und Architektur in denselben Runden

`init --explore` ergänzt nach der lokalen Trainingsauswertung einen festen,
ressourcenüberwachten Forschungsaufruf und zwei Grapharchitekturversuche.
Waren die letzten drei Forschungsvorschläge ungültig, geschieht das nach
abgelehnten Runden nur noch in jeder zehnten Runde.
Der tatsächliche eigene Modellstand erzeugt Fachbezeichnung, Hypothese,
Solver und Prüfer. Ungültige Ausgaben werden gespeichert. Ohne externe
Referenz werden keine Forschungsbehauptungen bestätigt. Mit
`--research-reference /absoluter/pfad/referenz.json` wird ein unveränderlicher,
validierter Referenzsatz vorbereitet; Solver und Prüfer erhalten dessen
Antwortmarkierungen nicht. Format und Grenzen stehen im
[Forschungslabor](FORSCHUNGSLABOR-019.md).

Graphkandidaten werden für je `--meta-steps` Updates trainiert und auf
Validierung verglichen. Die zuvor ausgewählte Struktur kann im nächsten
Vergleich wiederkehren. Diese Strukturübernahme in den nächsten Versuch
ist keine Hauptmodellaktivierung. Forschungsgedächtnis liegt unter
`research/`, Berichte, Graphgewichte und Bundleexporte unter
`rounds/<Runde>/exploration-*/`. Auch diese Beobachtungen werden im
Lehrplangedächtnis vermerkt. [Architekturpfad](ARCHITEKTURLABOR-019.md).

## Optionaler systemd-Benutzerdienst

Eine Unit lässt sich ausschließlich vorbereiten:

```bash
/pfad/zum/python -m ugin.serviceunit \
  --project /absoluter/pfad/UGIN-OneBrain \
  --learning-home /absoluter/pfad/UGIN-Lerndaten \
  --python /absoluter/pfad/zur/umgebung/bin/python \
  --output /absoluter/pfad/ugin-learning.service
```

Der Generator installiert, aktiviert und startet nichts. Vorhandene Dateien
werden nicht überschrieben und die gespeicherte Lernfreigabe bleibt unverändert.
Auf des Besitzers Entwicklungs-PC ist die Unit bereits unter
`UGINDATA/ugin-learning.service` vorbereitet, aber nicht verlinkt oder aktiviert.

Die Unit verwendet CPUQuota von 50 % der erkannten Prozessorkapazität,
MemoryHigh von 45 % und MemoryMax von 50 %. Der Benutzermanager muss die
entsprechenden Cgroup-Controller bereitstellen. Diese Grenzen erfassen alle
Nachfahren des Dienstes, einschließlich neuer Prozessgruppen. Ein OOM kann
den Prozess beenden; die vorhandene Wiederaufnahme setzt beim letzten
vollständigen Checkpoint an.

`Restart=on-failure`, zehn Sekunden Abstand und höchstens drei Starts innerhalb
von fünf Minuten begrenzen Neustarts nach Supervisorfehlern. Nach erfolgreichem
Budgetabschluss erfolgt kein endloser Neustart. Der feste Stop-Helfer zieht
beim normalen Stop die Lernfreigabe zurück. Bei einem durch systemd gemeldeten
Fehler bleibt der vorhandene Wunsch run/pause/stop erhalten. Er erzeugt selbst
keine neue Run-Freigabe. Ein expliziter Stop wird nicht aufgehoben.

Falls der Besitzer diesen Dienst verwenden möchte, sind getrennt auszuführen:

```bash
systemctl --user link /absoluter/pfad/ugin-learning.service
./train.sh resume
systemctl --user start ugin-learning.service
systemctl --user status ugin-learning.service
systemctl --user stop ugin-learning.service
```

Die Option `enable` würde zusätzlich den Start beim Benutzerlogin vorsehen.
Sie wurde hier nicht ausgeführt. Pfade müssen nach einem Gerätewechsel neu
erzeugt werden. Der direkte Hintergrundweg `train.sh start` und der
systemd-Weg dürfen nicht gleichzeitig betrieben werden; die Lehrplansperre
verhindert überlappende Supervisoren.

Der Parser und die Stop-Helfer wurden geprüft. Zusätzlich lief ein echter
kurzlebiger Benutzerdienst auf diesem Linux-PC mit diesen Cgroup-Limits:
Supervisor gezielt beendet, automatischer Neustart beobachtet, Besitzerpause
blieb erhalten, danach zwei technische Trainingsschritte und Auswertung
abgeschlossen. Der Testdienst wurde entfernt; die vorbereitete dauerhafte
Unit wurde nicht aktiviert. Das belegt den lokalen Betriebsweg, keine
Langzeitstabilität oder produktive Installation des SÜU/USD-Dienstverbunds.


Nach `setup-training.sh` verwenden auch `start.sh` und `start-portable.sh` die
ausgewählte Python-Umgebung. Das ermöglicht den gemeinsamen Torch-Modellpfad
nach geprüfter Aktivierung, während ein unverändertes Basissystem weiter das
alte kleine NumPy-Modell starten kann. `UGIN_RUNTIME_PYTHON` überschreibt diese
Auswahl ausdrücklich. Für produktive getrennte Systemkonten muss die Laufzeit
weiterhin administrativ vertrauenswürdig eingerichtet werden.
