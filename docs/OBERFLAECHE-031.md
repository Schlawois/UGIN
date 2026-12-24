# Die gemeinsame Oberfläche (0.31)

Stand 23.12.2026. Der Besitzer hat den anklickbaren Entwurf angesehen und freigegeben, mit runden Knöpfen und rundem Eingabefeld.

**In dieser Version (0.26):** Die Oberfläche entstand für 0.31 und wurde hierher übernommen. UGIN selbst antwortet hier noch wie in 0.26, bis auf kleine Korrekturen, zum Beispiel beim Rechnen mit Tausenderpunkt. Listen, Rechnungen aus ganzen Sätzen und Rückfragen mit den Knöpfen Ja und Nein kamen erst mit 0.30. Was unten dazu steht, ist hier also noch nicht zu sehen.

## Wozu

UGIN hatte zwei verschiedene Oberflächen: am PC ein Fenster mit 11 Knöpfen und drei Spalten voller interner Kürzel, am Handy eine einfache Webseite. Jetzt ist es überall dieselbe App mit vier Bereichen: **Chat, Lernen, Schutz, Mehr**.

## Wege, die zur Wahl standen

| Weg | Für | Gegen |
|---|---|---|
| **Eine Seite für PC, Handy und Tablet (gewählt)** | überall gleich, nur einmal zu pflegen | am PC läuft UGIN im Browser |
| Nur das alte Fenster verschönern | wenig Umbau | zwei Oberflächen bleiben, Tk kann das Aussehen nicht |

## Aufbau

- `ugin/appui.py` enthält alles Gemeinsame: die Seite (HTML, CSS, JavaScript), `view()` (macht aus dem Status von UGIN einfache Sätze), `Api` (die erlaubten Aufrufe) und `LocalUI` (der kleine Server für den eigenen PC).
- `ugin/webportal.py` zeigt nach Passwort und Code dieselbe Seite. Anmeldung, Sperren und die Stick-Seite sind unverändert.
- `ugin/desktop.py` ist das alte Fenster. Es bleibt als Reserve: `./start.sh --window`. Von selbst öffnet es sich nur, wenn der PC gar keinen Browser starten kann. Meldet sich 20 Sekunden lang keiner, nennt das Terminal beide Wege.
- UGIN selbst antwortet wie vorher. Die Oberfläche liest nur den Status und die Antworttexte, darum passt sie auf 0.26 und auf spätere Versionen. Neu im Status sind zwei Angaben: ob UGIN gerade antwortet und welches Fach ein Experte gerade übt.
- Es gibt nur ein UGIN je Datenordner. Die Sperre dafür (`claim()`) nimmt der erste Start, bevor irgendein Dienst läuft. Ein zweiter Start (`join()`) öffnet nur die Seite des ersten. Endet der erste gerade, übernimmt der zweite und startet selbst, statt auf eine Seite zu warten, die nie kommt.

## Was man sieht

- **Chat:** Das Ergebnis steht vorn, darunter klein, wie UGIN es verstanden und geprüft hat. Fragt UGIN „Mit „ja“ mache ich es so …“, erscheinen die Knöpfe Ja und Nein. Sie schicken nur das Wort `ja` oder `nein`. Wartet UGIN nicht mehr darauf (Neustart, 5 Minuten, andere Nachricht), steht dort statt der Knöpfe „Diese Frage gilt nicht mehr“.
- **Eine Nachricht geht nicht verloren:** Nimmt UGIN sie nicht an, steht der Text wieder im Feld, vor dem, was inzwischen getippt wurde. Nur ein „ja“, das eine andere Frage getroffen hätte, kommt nicht zurück. Endet das Gespräch mit einer Frage, an der UGIN nicht mehr arbeitet, steht dort „Darauf kam keine Antwort“. Ein Entwurf bleibt auch über eine abgelaufene Anmeldung erhalten, nur in diesem Browser-Tab und nicht nach dem Abmelden. Am Handy macht die Eingabetaste eine neue Zeile, am PC sendet sie.
- **Wer weiter oben liest,** bleibt dort, auch wenn auf einem anderen Gerät etwas Neues kommt. Dann erscheint der Knopf „Neues weiter unten“.
- **Eine gezeigte Datei** bleibt ganz im Text. Auch wenn eine kopierte Antwort von UGIN darin steht, macht die Seite daraus weder Knöpfe noch Notizen.
- **Rechnungen** stehen ganz da, mit den Dingen aus der Frage: „3 Brötchen × 3,20 € = 9,60 €“. Die Zahlen und das Ergebnis kommen immer aus UGINs Antwort, aus der Frage nur Schreibweise und Name. Namen gibt es nur, wenn genau die Zahlen der Rechnung in derselben Reihenfolge in der Frage stehen, und nie bei „Hälfte“ oder „Prozent“ (die 2 und die 100 stammen dort von UGIN). Ein „=“ steht nur vor genauen Ergebnissen, gerundete heißen „etwa“.
- **Die Version** neben „UGIN“ prüft UGIN beim Start selbst (`version()`): die Nummer im Programm gegen die Tags im Git-Ordner. Genau auf einem Tag heißt sie „fertige Version“, danach „in Arbeit“. Wurde die Nummer vergessen, steht dort der letzte Tag mit „+“. Ohne Git gilt die Nummer im Programm. Der ganze Satz steht unter „Mehr“.
- **Der Ring** hat sechs Stücke für die sechs Fächer. Nennt eine Antwort ihr Fach, leuchtet sein Stück, sonst der ganze Ring.
- **Lernen:** Zustand, Pause, Stopp, der Lernvorschlag und die Fach-Experten.
- **Schutz:** Schutzdienst, zweite Prüfung, unverändertes Programm, offene Anträge.
- **Mehr:** Labore, Technik, Diagnose, am Handy die Sticks und Abmelden, am PC Beenden.

## Schutz am eigenen PC

- Der Server hört nur auf einer eigenen, zufälligen Adresse `127.x.y.z` dieses PCs, auf einem zufälligen Port. Nicht `127.0.0.1`: Browser schicken Cookies an jeden Port derselben Adresse, also auch an andere lokale Dienste.
- Hinein kommt nur, wer den Schlüssel aus `UGINDATA/state/admin/oberflaeche.html` hat. Der Ordner ist privat und für alle abgeschotteten UGIN-Prozesse unsichtbar. Jeder Schlüssel gilt einmal, danach steht ein neuer in der Datei.
- Browser speichern Sitzungs-Cookies im Klartext in ihrem Profil. Allen UGIN-Prozessen mit Netz (dem Lesen im Internet, der Seite im Heimnetz und dem Stick-Dienst) sind darum auch die Ordner der verbreiteten Browser verborgen.
- Ein „Ja“ gilt nur für die Frage, unter der es steht, in jeder Form, die UGIN als Ja nimmt („ja bitte“, „jo“). Ging das Gespräch auf einem anderen Gerät weiter, lehnt die Seite es ab und zeigt die neue Frage. Ein getipptes „ja“ gilt nur für das Ende des Gesprächs, das zuletzt im Bild war, nicht für eine Frage, die ungesehen weiter unten steht.
- Alle offenen Seiten teilen sich eine Abfrage (höchstens alle 4,5 Sekunden, der Schutzdienst alle 15), damit sein Anfragelimit nicht aufgebraucht wird.
- Jede Anfrage braucht den richtigen Rechnernamen (gegen DNS-Rebinding), jede Änderung zusätzlich den Seitenschlüssel im Kopf und die eigene Herkunft.
- Erreichbar sind nur die Aufrufe, die auch das alte Fenster hatte. Freigaben (`admin.*`) sind nie dabei, sie bleiben im eigenen USD-Dialog.
- Antworten von UGIN werden nur als Text eingesetzt, nie als HTML.

## Beenden

Ein geschlossener Browser-Tab beendet UGIN nicht. Beendet wird unter **Mehr → UGIN beenden** oder mit Strg+C im Terminal. Ein zweites `./start.sh` öffnet die laufende Oberfläche wieder.
