# UGIN

**UGIN ist eine selbst gebaute KI für den eigenen PC.** Sie versteht Deutsch, übt selbst und antwortet ohne Cloud und ohne fremde Modell-API. Ein Projekt von Schlawois, programmiert mit Hilfe von Claude.

> **Du siehst Version v0.26 vom 24.11.2026.** Das ist absichtlich ein älterer Stand: Öffentlich ist immer die Version, die zwei hinter der neuesten liegt. Die neueste ist privat. Neuer sind nur die Oberfläche (aus Version 0.31) und kleine Korrekturen, zum Beispiel beim Rechnen mit Tausenderpunkt.
>
> Interne Berichte, Übergaben, Anforderungstexte und die Liste offener Punkte der Abschottung fehlen hier. Darum führen manche Verweise in den Anleitungen ins Leere.

## Was UGIN kann

- **Fragen beantworten:** Du schreibst auf Deutsch, UGIN antwortet im Chat. Beim Rechnen sorgt ein exaktes Rechenwerkzeug dafür, dass das Ergebnis stimmt.
- **Selbst lernen:** UGIN übt in sechs Fächern: Mathematik, Physik, Programmierung, Sprache, Logik und Forschung. Etwas Neues gilt erst, wenn es vorher festgelegte Prüfungen besteht.
- **Im Internet nachlesen:** nur lesend und für neues Wissen nur bei Quellen aus einer festen Liste.
- **Vom Handy oder Tablet aus:** Im Heimnetz lässt es sich im Browser bedienen, mit Passwort und Einmalcode.
- **Hilfe annehmen:** Andere PCs können über einen USB-Stick beim Training mitrechnen.

## Was UGIN nicht darf

- **Schreiben** darf es nur in seinen eigenen Datenordner `UGINDATA`.
- **Hochladen** darf es nur, wenn der Besitzer das einzeln freigibt.
- **Selbst geschriebener Code** läuft nur in einer abgeschotteten Umgebung ohne Netz.
- **Anhalten** geht jederzeit: `./emergency-stop.sh` beendet alles.

## Ehrlich gesagt

UGIN ist ein Forschungsprojekt und kein fertiges Produkt. Es ist klein, kann sich irren und ist weit weg von einer allgemeinen KI. Entwickelt und getestet wird es auf einem einzigen PC mit Linux Mint.

## Ausprobieren

Nötig sind Linux, Python ab 3.10, NumPy, Tk und bubblewrap. Unter Mint: `sudo apt install python3-venv python3-tk python3-numpy bubblewrap`.

```bash
bash install.sh   # prüft, ob alles da ist
bash start.sh     # öffnet UGIN im Browser
bash test.sh      # führt alle Tests aus
```

Dieser schnelle Start ist zum Ausprobieren gedacht und kein vollständiger Schutz gegen schädlichen Code.

## Anleitungen

Manche Anleitungen sind älter als der Code. Die Zahl im Dateinamen nennt die Version, aus der sie stammen.

- [Die Oberfläche: Chat, Lernen, Schutz, Mehr](docs/OBERFLAECHE-031.md)
- [Lernen starten, anhalten, fortsetzen](docs/BETRIEB-019.md)
- [Fächer und Fach-Experten](docs/FACHEXPERTEN-023.md)
- [Website und USB-Sticks](docs/WEB-UND-STICKS-021.md)
- [Abschottung: was UGIN darf und was nicht](docs/ABSCHOTTUNG-022.md)
- [Aufbau des Programms](docs/ARCHITEKTUR.md)
- [Installation mit getrennten Konten (Stand 0.10)](docs/INSTALLATION.md)
- [Prüfberichte](docs/ABNAHME.md)

## Rechte

Es gibt keine Lizenz, alle Rechte bleiben bei Schlawois. Ansehen ist erlaubt, weiterverwenden nur mit Erlaubnis.
