# Gemeinsame Trainingssteuerung 0.21 (P1.1) und Ergebnisquarantäne (P1.3)

## Desktop ↔ moderner Lehrplan-Supervisor

Entscheidung: Ist ein moderner Lernplan (`train.sh init`, Datei `plan.sha256`)
im konfigurierten Lernordner vorhanden, ist **dieser** die autoritative
Modellgeneration für die Trainingsknöpfe. Ohne Plan bleibt der ältere
In-Process-Lerner aktiv (unverändertes Verhalten).

- `ugin/supervisorctl.py` – `Supervisor(home)` schreibt dieselbe
  `request.json` und liest dieselbe `state.json` wie `train.sh`/`learningplan`.
  Lebendigkeit wird über das Kernel-`flock` auf `learning.lock` bestimmt (kein
  PID-/Lockdatei-Raten). `start` setzt `run` und startet nur dann einen
  Supervisorprozess (`python -m ugin.learningplan run`, eigene Session), wenn
  keiner läuft; sonst `resumed`. Ein erschöpftes Rundenbudget wird nicht
  verlängert (`budget_exhausted`; `extend` bleibt Besitzerentscheidung).
- `App(learning_home=…)` – `learning.start`/`learning.pause` gehen an den
  Supervisor; `learning.stop` stoppt alten Lerner, Weltlabor, laufende Inferenz
  **und** den Supervisor. Start wird abgewiesen, solange der alte Lerner oder
  das Weltlabor läuft (keine zweite parallele Lernschleife). `status` liefert
  `supervisor` (Phase, Runden, aktueller Trainerzustand), der Desktop zeigt
  „Lehrplan x/y · Phase · läuft/ruht“.
- Der Lernordner wird **nur explizit** gesetzt: `UGIN_LEARNING_HOME` (von
  `start.sh`/`start-portable.sh` auf `UGINDATA/learning` vorbelegt) bzw. das
  Argument. Tests und fremde Datenordner steuern so nie den echten lokalen Plan.
- Interpreter des Supervisors: `UGIN_TRAINING_PYTHON` bzw. `.training-python`.

Beleg: `tests/test_supervisorctl021.py` startet über die echte App-API einen
echten Supervisor mit kleinem Plan, wartet auf echte Trainingsupdates, pausiert,
setzt fort und stoppt; zweiter Start erzeugt keinen zweiten Prozess.

Nicht abgenommen: der Systemdienst `ugin-brain.service` setzt
`UGIN_LEARNING_HOME` noch nicht (produktive Kontentrennung ist ohnehin nicht
installiert); keine manuelle Tk-Klickabnahme in dieser Sitzung.

## Ergebnisupload nach Pause/Stop

Bisher konnte nach `os.replace`, aber vor `Queue.complete`, eine ungebuchte
Datei `results/<job>-<sha>.pt` zurückbleiben. Jetzt verschiebt der Server sie
bei abgewiesener Buchung nach `results/unbooked/<job>-<sha>-<ns>.pt` mit
privatem Begleitdatensatz (Job, Worker, SHA, Zeit, Grund). Sie wird nicht
gelöscht, nie als Ergebnis ausgeliefert und bleibt dem Job eindeutig
zugeordnet. Beleg: `tests/test_result_quarantine021.py` (echter HTTP-Server).

Weiterhin offen aus P1.3: Semantik eines Datensatzwiderrufs mitten in einer
laufenden Runde; Vereinheitlichung älterer Verzeichnislocks.
