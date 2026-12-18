# Nachweis der kontrollierten Selbstverbesserung (0.21)

Stand 26.10.2026. Alle Zahlen stammen aus echten Trainings- und
Bewertungsläufen auf diesem Linux-PC (CPU, PyTorch 2.14.1+cpu, 4 logische
CPUs, Trainingsprozesse auf 2 CPUs und ≤ 50 % RAM begrenzt). Nichts ist
simuliert. Zustand: `UGINDATA/selfimprove/` (privat, nicht im Git),
Belegkopien: `work/v021/selfimprove-*`.

## Was „Selbstverbesserung“ hier bedeutet – und was nicht

UGIN verbessert sein **eigenes Lernverfahren** (Lernrate, Warmup,
Curriculum-Schwerpunkt) und seine **Modellarchitektur** (Breite und, seit
Phase 5, Tiefe 1–4 Blöcke) innerhalb fester Besitzergrenzen. Die Hypothesen entstehen aus UGINs eigenen
Messungen über eine **begrenzte, offengelegte Hypothesengrammatik**
(`selfimprove.propose`), nicht durch freie Erfindung des kleinen Modells.
Nicht veränderbar: Trainings- und Bewertungscode, Datensatz, Schrittbudget,
Schutzmodule, Rechte, Ressourcengrenzen und die Annahmeregel.
Programmcode-Änderungen laufen über den getrennten, USD-genehmigten Weg
`codeflow` (Beleg v020: synthetisierter Code, ≈4,84× schneller). Automatisch
läuft er in den Lehrplanrunden mit, sobald ein Workflow-Profil mit `code` und
USD-Endpunkt gesetzt ist (`docs/WORKFLOWS-020.md`). Die Freigabe bleibt
absichtlich manuell. Teil dieses Zyklus ist er nicht.

## Ablauf eines Zyklus (`python -m ugin.selfimprove cycle`)

| Schritt | Umsetzung |
| --- | --- |
| 1. Schwäche erkennen | Champion-Verfahren isoliert mit 3 Seeds trainieren; Lernkurve (Rückgang in der 2. Hälfte), Generalisierungslücke, Clipping-Anteil, Validierungs-NLL je Fach → Befunde |
| 2. Hypothese | aus den Befunden: z. B. Unteranpassung → Lernrate ×3, Breite ×2, Warmup ÷4; schwaches Fach → Fokus; Überanpassung → Tiefe/Breite ↓; zwei Änderungen, die am selben Elternverfahren je etwas brachten, aber unter der Annahmeregel blieben → **Kombination** (Phase 5); frühere Ergebnisse ordnen die Reihenfolge (Meta-Lernen), widerlegte Varianten und bekannte schlechtere Vorgänger werden übersprungen |
| 3. Experimentelle Änderung | neues, gebunden validiertes Verfahren (`validate_procedure`) |
| 4. Isolierter Test | jeder Lauf ein eigener Prozess über `resourcechild`: harte cgroup-Grenzen (`systemd-run --user --scope`, MemoryMax, kein Swap, CPUQuota). Ohne erreichbaren User-Manager gilt RLIMIT_AS, aber nur bei reiner CPU-PyTorch-Installation; mit CUDA-PyTorch bleibt dann nur die gemessene RAM-Überwachung. Dazu CPU-Affinität 50 %, nice, Compute-Lease, PDEATHSIG. Seit Phase 5 läuft jeder Lauf in einer **bubblewrap-Sandbox**: kein Netz, eigener PID-Namensraum, Host nur lesbar, privates `/tmp`, `/run`, `/dev/shm` und minimales `/dev` (plus GPU-Geräte), keine D-Bus-Sitzung. Das Home-Verzeichnis ist ausgeblendet, sichtbar sind dort nur das `ugin`-Paket und die Python-Umgebung. Lesbar ist der Selbstverbesserungsordner, schreibbar nur der eigene Laufordner; Pause/Stopp über `request.json`; Absturz/Speicherüberschreitung = isolierter Fehlschlag – außer nach einer Besitzer- oder Thermopause: dann stoppt der Zyklus (mögliche verschachtelte Zeitgrenze) |
| 5. Vergleich mit unveränderter Referenz | gleiche Seeds, Daten, Schritte; Auswahl nur auf Validierung; danach **versiegelte Aufgabenfamilien** (nie trainiert, nicht zur Auswahl benutzt) **und** seit Phase 5 ein **Audit-Satz je Zyklus**: bis zu 120 Aufgabenfamilien aus höheren Curriculum-Stufen (bis Stufe 8), die nie trainiert wurden (Abstammungsprüfung `ensure_unseen`). Bevorzugt werden Familien, die noch kein Zyklus geprüft hat; sind sie aufgebraucht, werden ältere Audit-Familien wiederverwendet, weiterhin nie trainiert (`audit-info.json`: `new`/`reused`). Dort darf der Kandidat nicht schlechter sein. Gibt es gar keine untrainierte Familie mehr, wird in diesem Zyklus nichts übernommen |
| 6. Übernahme | Regel: ≥ 2 % NLL-Gewinn, jeder Seed besser, kein Fach > 5 % schlechter, exakte Treffer nicht weniger → **provisorisch**; dann Bestätigung mit **frischen Seeds** (seit Phase 5 je Zyklus neu: Basisseed + 100 × Zyklusnummer) → `accepted` |
| 7. Rollback | scheitert die Bestätigung → automatische Rückkehr zum Elternverfahren; Absturz/Stopp während `provisional` → Rollback beim nächsten Start (`recover`); veränderte Beweisdatei → Rollback bei `verify`. Seit Phase 5 läuft es **automatisch** zu Beginn jedes Zyklus und prüft die bei der Annahme versiegelten SHA-256-Werte von Versionsdatei, Zyklusprotokoll und frischem Audit-Satz, außerdem von Ergebnis, Checkpoint und allen Bewertungsberichten jedes Laufs der Referenz, des gewählten Kandidaten und beider Bestätigungsgruppen (vor dieser Erweiterung angenommene Versionen: nur ihre damalige Liste); Besitzer: `rollback` |
| 8. Persistenz | unveränderliche Versionen `versions/vNNNN.json`, atomarer Zeiger `champion.json`, Wissen `knowledge.jsonl` (auch Fehlschläge) |

## Zyklus 1 – gemessene Ergebnisse

Datensatz: `studydata` Stufe 2, 1029 Aufgaben, familiengetrennt 605 train /
234 validation / 190 sealed; Fächer Mathematik, Logik, Sprache,
Programmierung, Physik, Forschung. 200 Updates je Lauf, Batch 4.
Referenz v0: Transformer 64×2, lr 3e-4, Warmup 50. Laufzeit 12 min 6 s.

**Diagnose (eigenständig):** Trainings-NLL fällt in der zweiten Hälfte noch
um 23,1 % bei Lücke 0,286 → *Unteranpassung*; 100 % der Updates über der
Clipgrenze → *instabil* (siehe Grenzen); schwächstes Fach *Logik* (NLL 3,698
vs. Mittel 3,109).

| Hypothese | Änderung | Validierung NLL-Gewinn | jeder Seed | schlechtestes Fach | exakt (3 Seeds) | Ergebnis |
| --- | --- | ---: | :---: | ---: | ---: | --- |
| lr_up | lr 3e-4 → 9e-4 | **+27,2 %** | ja | −17,8 % | 42 → 86 | ausgewählt |
| capacity_up | Breite 64 → 128 | +25,3 % | ja | −14,0 % | 42 → 85 | bestanden, nicht gewählt |
| warmup_down | Warmup 50 → 12 | +2,6 % | ja | −1,7 % | 42 → 42 | bestanden, nicht gewählt |
| lr_down | lr 3e-4 → 1e-4 | **−32,0 %** | nein | +56,4 % | 42 → 14 | **widerlegt** |

**Unbekannte Aufgaben (versiegelt, 570 Bewertungen = 190 × 3 Seeds):**
NLL −23,4 %, jeder Seed besser, alle Fächer besser (Forschung −22 %, Logik
−19 %, Mathematik −26 %, Physik −25 %, Programmierung −27 %, Sprache −21 %),
exakt gelöst 21 → 40.

**Bestätigung mit den Bestätigungsseeds 11/12/13 (beide Verfahren neu trainiert; diese Seeds sind fest und werden in jedem Zyklus wiederverwendet, „frisch“ heißt hier: nicht zur Auswahl benutzt):**
NLL −24,1 %, jeder Seed besser, exakt 20 → 37 → Version 1 `accepted`.

**Nach Neustart:** frischer Prozess `status` zeigt Champion v1; `verify`
bestätigt die drei Checkpoint-SHA-256; Neubewertung des Seed-1-Checkpoints in
einem neuen Prozess reproduziert NLL 2,48159 und 14 Treffer bitgleich
(`work/v021/reeval-seed1-sealed.json`). Zyklus 2 verwendet v1 als Referenz.

## Zyklus 2 – neuer Prozess, Referenz ist das verbesserte Verfahren v1

Laufzeit 14 min 31 s. **Diagnose:** weiterhin Unteranpassung (Rückgang 26,2 %
in der zweiten Hälfte, Lücke 0,345), schwächstes Fach weiterhin Logik;
Validierungs-NLL der Referenz jetzt 2,263 (Zyklus 1: 3,109).
**Meta-Lernen sichtbar:** die Hypothesen sind nach den in Zyklus 1 gemessenen
Effekten geordnet (lr_up +27 %, capacity_up +25 %, warmup_down +3 %); das
bekannte schlechtere Vorgängerverfahren (lr 3e-4) wird nicht erneut
vorgeschlagen, stattdessen ist warmup_up neu.

| Hypothese | Änderung | Validierung NLL-Gewinn | jeder Seed | schlechtestes Fach | exakt | Ergebnis |
| --- | --- | ---: | :---: | ---: | ---: | --- |
| lr_up | lr 9e-4 → 2,7e-3 | +7,3 % | ja | +0,9 % | 86 → 93 | bestanden, nicht gewählt |
| capacity_up | **Breite 64 → 128** (Architektur) | **+13,8 %** | ja | −7,0 % | 86 → 142 | ausgewählt |
| warmup_down | Warmup 50 → 12 | +3,3 % | ja | +0,6 % | 86 → 118 | bestanden, nicht gewählt |
| warmup_up | Warmup 50 → 100 | **−5,1 %** | nein | +10,9 % | 86 → 68 | **widerlegt** |

**Versiegelt:** NLL −8,8 %, jeder Seed besser, alle Fächer besser – am
stärksten die diagnostizierte Schwäche Logik (−25,1 %), dann Mathematik
−14,0 %, Forschung −11,4 %, Programmierung −9,4 %, Sprache −6,7 %, Physik
−5,9 %; exakt 40 → 73 von 570.
**Bestätigung (Bestätigungsseeds 11–13, wie in Zyklus 1):** NLL −8,7 %, Logik −31,2 %, exakt 37 → 67 →
Version 2 `accepted` (Transformer 128×2, lr 9e-4).

Kumuliert gegenüber dem Ausgangsverfahren v0 (gleiche versiegelte Aufgaben,
gleiches Schrittbudget): exakt gelöst 21 → 73 von 570, Validierungs-NLL der
Referenz 3,109 → 2,263 (v1) → v2 nochmals −13,8 %.

## Zyklus 3 – alle Hypothesen widerlegt, Champion bleibt v2

Laufzeit 28 min 28 s (breitere Modelle). Diagnose: Unteranpassung schwächer
(Rückgang 14,8 %), Validierungs-NLL der Referenz 1,952, Logik weiterhin
schwächstes Fach. Breite 256 liegt außerhalb der Besitzergrenze (≤ 128) und
wird deshalb nicht vorgeschlagen; erstmals wird der Fokus auf Logik getestet.

| Hypothese | Änderung | Validierung NLL-Gewinn | jeder Seed | schlechtestes Fach | exakt | Ergebnis |
| --- | --- | ---: | :---: | ---: | ---: | --- |
| lr_up | lr 9e-4 → 2,7e-3 | −14,3 % | nein | +21,5 % | 142 → 119 | widerlegt |
| warmup_down | Warmup 50 → 12 | −1,1 % | nein | +4,9 % | 142 → 137 | widerlegt |
| focus | halbe Batches aus Logik | −15,6 % | nein | **+110 %** | 142 → 85 | widerlegt (Vergessen) |
| warmup_up | Warmup 50 → 100 | −3,0 % | nein | +4,3 % | 142 → 127 | widerlegt |

Bemerkenswert: Die Gegenmaßnahme für die diagnostizierte Schwäche
(Logik-Fokus) hätte insgesamt um 15,6 % und das Fach Forschung um 110 %
verschlechtert; sie verletzte alle vier Annahmekriterien (Gewinn, jeder Seed,
Vergessen, exakte Treffer). Die frühere positive Erfahrung mit
lr_up (+27 % in Zyklus 1) überträgt sich nicht auf das breitere Modell; der
Wissenseintrag hält das fest und senkt die Priorität künftig. Für v2 ist in
der Grammatik nur noch lr ÷3 (3e-4 bei Breite 128) ungetestet: Die Hypothese
wurde erzeugt, fiel aber wegen des negativen Vorwissens und der Grenze von
vier Hypothesen pro Zyklus heraus. Ein lokales Optimum ist damit **nicht**
nachgewiesen.

## Echter Rollback nach Absturz

Der Rollback einer bereits provisorisch übernommenen Änderung wurde **real ausgelöst** – in einem separaten Ordner (`work/v021/rollback-demo`)
wurde Zyklus 1 deterministisch reproduziert (identischer versiegelter Gewinn
0,233687910108594), die Änderung lr ×3 provisorisch als v1 übernommen und der
gesamte Prozessbaum während der Bestätigung per **SIGKILL** beendet. Ein
frischer Prozess (`selfimprove recover`) setzte den Champion automatisch auf
v0 zurück, markierte v1 als `rolled_back` („crash or stop before
confirmation“) und protokollierte den Rollback im Wissensspeicher. Belege:
`work/v021/rollback-demo-kill.json`, `rollback-demo-recover.json`,
`rollback-demo/knowledge.jsonl`. Signalweg: SIGKILL an die Prozessgruppe des
Zyklus; das Trainingskind (eigene Session) endet über `PR_SET_PDEATHSIG`.
Restprozesse und Compute-Lease wurden in der Sitzung per `ps`/`flock` geprüft
(frei), aber nicht als Datei archiviert. Ein Rollback bei gescheiterter
Bestätigung ist zusätzlich mit synthetischen Messwerten getestet
(`test_selfimprove021`).

## Temperaturschutz während der Zyklen

Die Zyklen 1–3 und die Rollback-Demonstration liefen über
`learningplan.bounded_task`, das damals **keine** Temperaturpause hatte (Befund
der unabhängigen Prüfung). Seit 26.10.2026 pausiert auch dieser Pfad ab 90 °C
und setzt ≤ 75 °C fort (`resourceguard.ThermalGuard`, Protokolleintrag
`[ugin thermal]` im Aufgabenlog). Läuft das Zeitbudget eines Zyklus während
einer Pause ab, stoppt er geordnet, und eine bereits provisorische Übernahme
wird beim Stopp sofort zurückgerollt. Seit Phase 5 **setzt ein neuer Start den
unterbrochenen Zyklus fort**: abgeschlossene Läufe werden aus dem Zyklusordner
wiederverwendet, die Unterbrechung wird im Zyklusprotokoll vermerkt.

## Grenzen (ehrlich)

- Der Vorrat an untrainierten Aufgabenfamilien ist endlich (Curriculum bis
  Stufe 8). Bei Trainingsstufe 2 reicht er für etwa zwei Zyklen mit nur
  neuen Audit-Familien; danach werden ältere wiederverwendet. Mit jeder
  Wiederverwendung sinkt die Aussagekraft gegenüber wirklich frischen Aufgaben.
- Begrenzter Suchraum: zehn Hypothesenarten (Lernrate ×3/÷3, Warmup ÷4/×2,
  Breite ×2/÷2, Tiefe ±1, Fachfokus, Kombination zweier knapp gescheiterter
  Änderungen), höchstens vier pro Zyklus. Die Phase-5-Erweiterungen (Tiefe,
  Kombination, frischer Audit, Sandbox, Sticks) sind mit Tests und einem kurzen
  echten Sandbox-Zyklus belegt, aber noch nicht in langen Zyklen gemessen. Das ist kontrollierte Verfahrensoptimierung, keine offene
  Algorithmenerfindung.
- Die Clipping-Heuristik meldet bei diesen kleinen Modellen immer „instabil“:
  die Gradientennorm liegt in allen 200 Updates über der Clipgrenze 1,0
  (Minimum 1,56 im Referenzlauf von Zyklus 1). Die daraus abgeleitete
  Hypothese lr_down wurde korrekt widerlegt; die Heuristik sollte verfeinert
  werden.
- Gleiches Schrittbudget heißt nicht gleiche Rechenzeit: breitere Modelle
  kosten mehr pro Update. Die Parameterzahl steht im Beleg.
- Die absoluten Leistungen sind klein: Champion v2 löst exakt 73 von 570
  Bewertungen (190 versiegelte Aufgaben × 3 Seeds), im Mittel ≈ 24 von 190. Der Nachweis betrifft die **gemessene relative Verbesserung** und
  den sicheren Ablauf, nicht allgemeine Kompetenz.
- Die Datenbasis ist synthetisch und exakt prüfbar; reale Sprach- oder
  Forschungsaufgaben sind damit nicht abgedeckt.

## Mitrechnende USB-Sticks (Phase 5)

Sind Stick-Worker online, verteilt der Zyklus Referenz- und Experimentläufe
auf sie und rechnet parallel selbst (`docs/WEB-UND-STICKS-021.md`). Bewertung,
Auswahl, Annahme, die Bestätigungsläufe und der frische Audit-Satz bleiben
auf dem Haupt-PC. Ein Stick-Ergebnis wird mit Stick-Name und Auftrag im
`result.json` des Laufs vermerkt (`stick`). Schlägt etwas fehl, das ein
Stick geliefert hat, wird es verworfen und der Lauf lokal von vorn trainiert.
Das betrifft eine unvollständige Lernkurve, eine scheiternde Bewertung und
einen nicht fortsetzbaren Zwischenstand. Der Zyklus bleibt also nie an einer
Stick-Lieferung hängen. Hat eine Stick-Lieferung einmal Training und
Bewertung hier bestanden (`stick.json`: `verified`), gelten spätere Fehler,
etwa eine weitere Bewertung, als normale Lauffehler und verwerfen sie nicht.
Offene Stick-Aufträge werden bei jedem Abbruch zurückgezogen, ebenso beim
Fortsetzen ohne Sticks. Bei einer Übernahme nach
abgezogenem Stick steht dort auch der Schritt, ab dem lokal weitergerechnet
wurde. Belegt durch `tests/test_sticks021.py` (`StickPoolTests`,
`SelfImproveOffloadTests`, `PulledStickTests`).
