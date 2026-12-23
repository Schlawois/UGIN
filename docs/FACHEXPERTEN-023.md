# Chat und Fach-Experten (Entscheidung 17)

Stand 11.11.2026. Die Fach-Experten sind der Werkzeugkasten des Kerns: Eine
Frage wird ihrem Fach zugeordnet, der Experte dieses Fachs beantwortet sie,
und die Antwort geht zurück in den Chat. Hat ein Fach noch keinen geprüften
Experten, antwortet der Kern selbst. Die Modelle liegen auf der Festplatte;
geladen wird nur das eine, das eine Frage gerade braucht.

## Was im Chat antwortet

Jede Frage wird einem Fach zugeordnet (Mathematik, Physik, Programmierung,
Sprache, Logik, Forschung). Das Fach erkennt der Kern selbst, sobald er das
nachweislich kann:

- **Lernen:** Der Lehrplan enthält die Aufgabe „Fachwahl“ („Zu welchem Fach
  gehört: …?“), 200 Fragen pro Fach aus allen Stufen: Der Kern soll auch das
  Fach von Aufgaben erkennen, die nur ein Experte lösen kann. Jede liegt in
  derselben Aufteilung wie die Frage, die sie zitiert; eine zurückgehaltene
  Frage wird so nie im Training gezeigt, nicht einmal ihr Text. Die Fachwahl zählt in jeder Lernrunde mit
  wie ein Fach, aber nicht für die Stufe.
- **Nachweis:** Der Chat fragt das Modell, das für die Fachwahl übernommen ist
  (sonst das Gesamtmodell), nach dem Fach, wenn es in seiner Übernahmeprüfung
  alle von mindestens 12 Fachwahl-Aufgaben aus nie gezeigten Familien richtig
  hatte: so gut wie der Verteiler, den er ersetzt.
  Nennt er kein bekanntes Fach oder geht dabei etwas schief, entscheidet der
  Verteiler.
- **Verteiler bis dahin:** ein Zeichenfolgen-Profil je Fach aus den
  Trainingsfragen des Lehrplans, auch für Fragen ohne Fachbegriff wie „3+4“.
  Auf 2000 Fragen aus nie gelernten Aufgabenfamilien lag er am 11.11.2026
  immer richtig. Das damalige 8-Schichten-Modell erkannte das Fach noch nicht
  (49 von 360); es hatte die Fachwahl nie gelernt.

Fragt der Chat den Kern nach dem Fach, dauert eine Antwort etwa 8 Sekunden
länger. Dann gilt:

1. Hat das Fach ein eigenes geprüftes Modell (seinen Experten), antwortet
   dieses.
2. Sonst antwortet ein als Ganzes übernommenes Modell, falls es eines gibt.
3. Sonst antwortet das alte kleine Chatmodell.

Jede Antwort nennt das Fach und ob der Fach-Experte oder der Kern
geantwortet hat. `Modellstatus` im Chat zeigt, welche Fächer umgestellt sind. Die Antwort eines
übernommenen Modells dauert etwa 10 Sekunden: Es wird für jede Frage frisch in
einer Sandbox ohne Netz geladen.

## Aufgaben zerlegen

Eine Rechenaufgabe zerlegt der Kern in einzelne Schritte, Punkt vor Strich
zuerst. Jeden Schritt gibt er an das Modell, das Mathematik beantwortet (den
Experten oder sich selbst), und reicht das Ergebnis an den nächsten Schritt
weiter. Bei `4+3×2` fragt er zuerst „Was ist 3*2?“, dann „Was ist 4+6?“, und
gibt das Endergebnis aus. Das exakte Rechenwerkzeug prüft jeden Schritt mit:
Ein falscher Schritt wird genannt, und der Kern rechnet mit dem geprüften
Wert weiter. So bleibt das Ergebnis richtig, und man sieht, wo das Modell noch
Übung braucht. Höchstens 8 Schritte, je etwa 9 Sekunden; Gleichungen mit x,
Prozent und „erkläre …“ rechnet weiter direkt das Rechenwerkzeug. Ohne
übernommenes Modell rechnet ebenfalls das Rechenwerkzeug.

Probe am 12.11.2026 mit dem Modell aus Runde 421: `4+3×2` → Schritt 3*2
falsch (9), 4+6 richtig, Ergebnis 10.

## Aufgaben für mehrere Experten

Eine Verbundaufgabe verkettet 2 bis 6 Fächer; jeder Schritt nimmt das
Ergebnis des vorigen:

```
Verbund: Buchstaben in Sommer > mal 3 > Weg das m plus 16 m > Python das % 4 > Folge das, 3, 4, 5 > wahr und das
```

Ob eine Aufgabe eine Kette braucht, entscheidet der Kern selbst: Seine
Fach-Erkennung kennt neben den sechs Fächern die Antwort „Planung“ (eine
Aufgabe für mehrere Experten nacheinander) und startet dann den Ablauf. Bis
seine eigene Erkennung freigeschaltet ist, entscheidet der Verteiler, der die
Ketten ebenfalls aus dem Lehrplan kennt. `Verbund: …` erzwingt eine Kette.

Der Kern plant Schritt für Schritt: Er bekommt die Aufgabe und das letzte
Ergebnis und nennt das Fach und die Frage für den nächsten Schritt, am Ende
das Ergebnis. Planen heißt dabei nur zuordnen und abschreiben (das letzte
Ergebnis, Zahlen und Wörter der Aufgabe); jede Rechnung machen die
Experten. Deshalb steht bei der Forschungsfrage die Folge in der Aufgabe. Das Modell des Fachs antwortet, die Antwort geht zurück an den
Kern (Kern → Sprache → Kern → Mathematik → … → Kern). Das Planen lernt der
Kern im Lehrplan („Planung“: 2000 feste Ketten, 400 je Länge, je Kette drei
Zwischenstände ab einer festen, je Kette anderen Stelle: viele verschiedene
Ketten, damit er das Abschreiben allgemein lernt; aufgeteilt wie jede
Aufgabenfamilie, zurückgehaltene Ketten lernt er nie). Jeder Schritt ist eine Frage, die der Lehrplan seines Fachs
trainiert: Der Experte kennt sie, neu ist nur die Kette. Die Hälfte der
Prüfketten (201) steht in keinen Lerndaten und dient nur der
Übernahmeprüfung für den Chat. Planungsaufgaben sind länger als die übrigen
(bis 256 Bytes); ein Lernordner mit kleinerem Kontext lässt sie aus.

Dazu kommen 1500 Abschreibübungen: jeweils nur der erste Schritt einer
weiteren Kette, die kein Experte beantwortet. Beginnt sie mit Sprache, steht
darin ein erfundenes Wort („Lezaner“), das der Kern nur abschreiben, nie aus
dem Gedächtnis nennen kann; sonst schreibt er Zahlen der Aufgabe ab. Vorher
schrieb er bei zurückgehaltenen Ketten oft ein Wort, das er kannte, statt das
der Aufgabe („Dorf“ → „Dorkor“). Planung bekommt dafür mehr Anteil am
Training (38 % statt 30 %; Besitzer, 18.11.2026). Gemessen am 17.11.2026 in
zwei Läufen: Planungsschritte 918 → 968 von 1068 richtig, erste Schritte
128 → 163 von 221, etwa 4 Prüfpunkte weniger. Eine Übung je Trainingskette
statt ihrer dritten Zeile hielt die Punkte, plante aber kaum besser (928).

Gemessen wird jeder Schritt einer Kette, nicht nur der erste: Die Prüfung
nimmt aus jeder Kette eine Zeile, und die Zeilen einer Kette beginnen an
einer festen, je Kette anderen Stelle. Beim Lernen zählt jedes Fach so viel,
wie es Aufgaben hat, egal wie lang seine Antworten sind; innerhalb eines
Fachs zählt jedes Zeichen gleich (lange Wissensantworten behalten so ihr
Gewicht). Vorher nahmen die langen Planungsantworten über 90 % des
Lernsignals, und der Kern vergaß dabei die übrigen Fächer. Eine Runde, die
beim Planen klar zulegt, darf insgesamt bis zu fünf Prüfpunkte verlieren
(Entscheidung 18); sonst gilt die strenge Annahmeregel. Klar zulegen heißt:
mindestens 2 % aller zurückgehaltenen Planungsschritte mehr gelöst (bei 663
Schritten 14). Die Prüfung misst dafür jeden zurückgehaltenen Schritt, nicht
nur ihre 16 Planungsaufgaben: Von denen löste der Kern am 18.11.2026 schon 15,
ein Fortschritt war dort nicht mehr zu sehen. Gezählt wird mit einem
Durchlauf je 32 Schritte: Eine Antwort gilt als gelöst, wenn das Modell jedes
ihrer Zeichen nach den vorigen als wahrscheinlichstes vorhersagt; genau dann
schreibt es sie auch Zeichen für Zeichen so. Am Kandidaten von Runde 474 auf
der Grafikkarte: 590 von 663 in 10 Sekunden statt in 610, keine Aufgabe weicht
ab.

**Planungsstufen** (Besitzer, 18.11.2026): Löst eine angenommene Runde alle
zurückgehaltenen Planungsschritte, prüft der Lehrplan auf den versiegelten
nach, ob der Kern es wirklich kann. Sind auch dort alle richtig, lernt er ab
der nächsten Runde schwierigere Ketten dazu: 800 Ketten mit 7 und 8
Schritten, in denen sich Mathematik, Physik und Programmierung wiederholen
(aufgeteilt wie alle Ketten, die zurückgehaltenen messen die neue Stufe).
Sonst übt er mit etwa 400 neuen Ketten aller Längen seiner Stufe, die nur im
Training stehen. Jede weitere Lücke ersetzt sie durch neue, und mit der
schwierigeren Stufe fallen sie weg: So bleibt der Planungsanteil am Training
begrenzt (38 % ohne Übungsketten, 43 % mit, 44 % auf Stufe 1, 49 % dort mit
Übungsketten). Die Nachprüfung läuft auf der Grafikkarte, und die neue Stufe
gilt erst, wenn die Runde gespeichert ist. Die Runde vermerkt das Ergebnis
unter `planning_mastery`. Eine weitere Stufe nach den 8-Schritt-Ketten gibt
es noch nicht. Der Chat führt Ketten mit bis zu 8 Schritten aus.

Wie weit das trägt, misst

```bash
./train.sh verbund --device cuda
```

auf zurückgehaltenen Ketten je Länge, einmal mit dem Kern für alle Schritte,
einmal mit den Fach-Experten, und zählt, wo die übrigen zuerst scheiterten
(an der Planung oder an einem Fach). Ziel des Besitzers: 3 Ketten mit allen
sechs Fächern richtig. Ausgangspunkt am 12.11.2026: 0 von 10 bei jeder Länge.

## Übernahme

```bash
./train.sh chat
```

Der Befehl bietet dem Chat die jüngsten angenommenen Modelle an: den Kern und
jeden Fach-Experten.

- **Prüfmenge:** je Fach bis zu 16 Lehrplanaufgaben höherer Stufen, die keinem
  der angebotenen Modelle je gezeigt wurden und keinem, das heute ein Fach
  beantwortet. Aufgaben früherer Übernahmen
  kommen erst wieder dran, wenn die frischen aufgebraucht sind.
- **Vergleich:** Die Modellregistrierung
  ([MODELLUEBERNAHME-012.md](MODELLUEBERNAHME-012.md)) vergleicht jedes Angebot
  mit dem, was das jeweilige Fach heute beantwortet.
- **Regel:** Besteht ein Angebot die bisherige Regel als Ganzes, wird es als
  Ganzes übernommen. Sonst wechseln nur die Fächer ohne Verschlechterung
  (nicht weniger gelöste Aufgaben, NLL höchstens 2 % höher), und auch nur,
  wenn diese Fächer zusammen die bisherige Regel bestehen (mindestens eine
  Aufgabe mehr gelöst, NLL mindestens 1 % niedriger). Kein Fach wird
  schlechter, weil ein Fach mit Verschlechterung sein Modell behält.
- **Experten:** Ein Experte übernimmt nur sein eigenes Fach, nie ein anderes.
  In fremden Fächern kann er Gelerntes verloren haben, und das sieht die
  Prüfmenge aus neuen Aufgaben nicht.
- **Nichts bestanden:** Dann ändert sich nichts.
- **Ganzes Fach gesehen:** Ein Experte, der jede Prüfaufgabe seines Fachs schon
  im Training hatte (ab Stufe 8), lässt sich nicht prüfen und wird nicht
  angeboten; sein Fach bleibt beim bisherigen Modell.

Der Befehl startet kein Training. Er braucht je Angebot einige Minuten.

Zurück zum alten Chatmodell in allen Fächern:

```bash
python -m ugin.modeldeploy --registry UGINDATA/state/demo-config/runtime disable
```

## Ehrliche Sicherheit

Nach jeder Lernrunde wird das gewählte Modell geeicht: Eine einzige
Temperatur, bestimmt auf einer ausgewogenen Stichprobe der Validierung, wird
fest in das Modell eingerechnet. Die Antworten ändern sich dadurch nicht. Das
Modell ist danach bei falschen Antworten nicht mehr übertrieben sicher. Ohne
das fiel das 8-Schichten-Modell in der Übernahmeprüfung durch, obwohl es mehr
Aufgaben löste: Bei ungelernten Aufgabenarten war es sich seiner falschen
Antworten zu sicher (gemessen am 10.11.2026: beste Temperatur 1,65).

## Fach-Experten

```bash
./dauerbetrieb.sh stop
./train.sh experts
./dauerbetrieb.sh start
```

Danach folgt auf jede abgeschlossene Runde des Kerns eine Runde eines
Fach-Experten. Welches Fach dran ist, entscheidet der Bedarf: Zwei von drei
Experten-Runden bekommt das Fach, dessen Modell den größten Anteil seiner
Prüfaufgaben nicht löst (nie zweimal hintereinander dasselbe). Jede dritte
Runde geht reihum, damit kein Fach ewig wartet. Ein Experte ist ein eigener
Lernordner unter `UGINDATA/learning/experts/<Fach>`:

- Er startet als Kopie des Kernmodells von diesem Zeitpunkt.
- Er sieht nur die Aufgaben seines Fachs.
- Eine Runde zählt nur, wenn sie in seinem Fach mehr Prüfaufgaben löst als
  sein Ausgangsmodell.
- Er lernt sein ganzes Fach, alle Stufen: So kann er Aufgabenarten lösen,
  die der Kern noch nicht erreicht hat. Genau solche Aufgaben stellt die
  Übernahmeprüfung für den Chat. Start, Pause und Stopp
  des Lernens gelten auch für ihn.
- Wird der Kern in einem Fach besser als dessen Experte, macht der Experte
  vom Kern aus weiter. Verglichen wird einmal je neuem Kernmodell, auf den
  Prüfaufgaben des Experten; dessen bisherige Runden bleiben als Verlauf.

Ein Experte, der immer wieder scheitert, wird nie pausiert (Besitzer,
23.11.2026). Nach 3 abgelehnten Runden mit gleichen Daten vom selben Modell
steigt er eine Leiter hinauf:

1. **härter:** neue Übungsaufgaben genau der Aufgabenarten, die sein
   behaltenes Modell nicht kann (bis 400 je Art, nur im Training, nie in
   Prüfung oder versiegeltem Teil), und doppelt so viele Schritte.
2. **neu aus dem Kern:** dieselbe Übung mit neuen Aufgaben und doppelten
   Schritten, gestartet vom aktuellen Modell des Kerns.
3. **neu von Grund auf:** dieselbe Übung mit dreifachen Schritten, gestartet
   von frischen Gewichten.

Jede Stufe bekommt 3 Runden, danach kommt die nächste; nach Stufe 3 beginnt
es wieder mit Stufe 1. Jede Runde der Leiter bekommt neue Übungsaufgaben,
die die vorigen ersetzen. Geprüft wird immer gegen das behaltene Modell des
Experten, mit denselben Regeln wie jede andere Runde. Eine angenommene
Runde, neue Daten oder die Übernahme eines besseren Kernmodells setzen die
Leiter zurück. In `state.json` steht bei jeder Runde der Leiter unter
`escalation`, welche Stufe sie war und warum (`reason`).

Scheitert eine Experten-Runde mit einem Fehler, lernt der Kern trotzdem
weiter; der Fehler steht in `state.json` unter `expert_error`.
`./dauerbetrieb.sh status` zeigt je Fach angenommene und gelaufene Runden.

Der Kern lernt dadurch halb so schnell. In den Chat kommt je Fach nur, was
die Übernahmeprüfung besteht.
