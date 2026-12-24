# UGIN im Browser (iPad) und USB-Stick-Worker (Stand 021, Phase 5)

Zwei neue Wege, beide nur für den Besitzer eingerichtet:

1. **Website** – UGIN vom iPad/Handy/Laptop aus bedienen: Status, Chat,
   Training starten/pausieren/stoppen, Sticks verwalten. Anmeldung mit
   **Passwort + Code aus Google Authenticator** (Standard) oder, als zweite
   Möglichkeit, **Passwort + Code per E-Mail**.
2. **USB-Sticks** – ein Stick für Windows, Linux und macOS. Am PC eines
   Freundes (mit dessen Erlaubnis) gestartet, meldet er sich bei UGIN, bekommt
   Trainingsaufträge und schickt laufend Zwischenstände zurück. Abziehen ohne
   Abmelden ist erlaubt: höchstens die letzten ~20 Sekunden Arbeit gehen
   verloren, ein anderer Stick oder der Haupt-PC macht vom letzten Stand weiter.

Standard ist **nur das Heimnetz**. Erreichbarkeit aus dem Internet ist bewusst
nicht eingerichtet (siehe „Offene Entscheidung“ unten).

## Website einrichten und starten

```bash
cd ~/UGIN
./web.sh setup          # Passwort (mind. 12 Zeichen) + QR-Code für Google Authenticator
./web.sh email-setup    # optional: eigenes E-Mail-Konto für Codes per E-Mail
./web.sh start          # Website (Port 8443) + Stick-Gateway (Port 8444)
```

`setup` zeigt einen QR-Code; in Google Authenticator „+ → QR-Code scannen“.
Zur Bestätigung fragt `setup` einmal den aktuellen 6-stelligen Code ab; erst
dann wird gespeichert (`UGINDATA/web/portal.json`, nur für dich lesbar). Das
Passwort wird nur als scrypt-Hash gespeichert.

`start` gibt die Adresse(n) aus, z. B. `https://192.168.1.20:8443`, und den
SHA-256-Fingerabdruck des Zertifikats. Auf dem iPad diese Adresse in Safari
öffnen. Das Zertifikat ist selbst erstellt; Safari warnt deshalb beim ersten
Mal. Prüfe den Fingerabdruck oder installiere `UGINDATA/web/cert.pem` auf dem
iPad als Profil (per AirDrop/E-Mail senden → Einstellungen → Profil laden →
Allgemein → Info → Zertifikatsvertrauenseinstellungen → voll vertrauen).

E-Mail-Codes: `email-setup` fragt SMTP-Server, Port, Konto und ein
**App-Passwort** deines E-Mail-Anbieters ab (z. B. Gmail: App-Passwort statt
Kontopasswort). Die Daten liegen nur in `UGINDATA/web/email.json` (Rechte 0600).
Auf der Anmeldeseite gibt es dann „Code per E-Mail“.

### Schutz der Website

| Schutz | Umsetzung |
|---|---|
| Verschlüsselung | nur HTTPS, TLS ≥ 1.2, HSTS |
| Anmeldung | Passwort (scrypt) **und** zweiter Faktor (TOTP RFC 6238 oder E-Mail-Code, 10 min gültig, 3 Versuche; die Anmeldung bleibt so lange offen) |
| Wiederholungsschutz | jeder Authenticator-Code nur einmal verwendbar |
| Sperre | 5 Fehlversuche → 15 Minuten Sperre je Adresse |
| Sitzung | an die IP-Adresse gebunden, 30 min Leerlauf, höchstens 12 h; Cookies `Secure`, `HttpOnly`, `SameSite=Strict` |
| Formulare | CSRF-Token; Content-Security-Policy `default-src 'self'` |
| Heikle Aktionen | Stick sperren nur mit einem **frischen** Authenticator-Code; nach 5 falschen Codes 15 Minuten Sperre |
| Verbindungen | höchstens 32 gleichzeitig, davon höchstens 8 von einer Adresse. TLS-Handshake, Anfragekopf und das Login-Formular haben je eine Gesamtfrist (15 s, 20 s bzw. 30 s). Stille oder tröpfelnde Verbindungen blockieren weder Website noch Stick-Gateway |
| Protokoll | `UGINDATA/web/audit.jsonl` (0600), ohne Passwörter/Codes; eine Sperre wird einmal protokolliert, nicht bei jedem weiteren Versuch |
| Rechte | Die Website hat keine neuen Rechte: sie nutzt dieselben Aufrufe wie der Desktop. Sicherheitsdienste, Freigaben und Grenzen sind von hier aus nicht erreichbar. |

Hinweis: `./web.sh start` lauscht auf allen Netzwerkschnittstellen (`0.0.0.0`).
In einem fremden WLAN (Café, Hotel) wäre die Anmeldeseite dort sichtbar.
Passwort und zweiter Faktor schützen trotzdem, aber dann besser nicht starten
oder mit `UGIN_WEB_HOST=<Heimnetz-IP> ./web.sh start` binden.

## USB-Stick erstellen

Voraussetzung: Stick mit **exFAT** formatieren. FAT32 kann unter Linux keine
ausführbaren Dateien und hat eine 4-GB-Dateigrenze; NTFS läuft unter macOS nur lesend.

```bash
# 1. Einmalig: portable Laufzeiten herunterladen (siehe „Downloads“).
./web.sh fetch-runtimes --cache ~/ugin-runtimes
# 2. Stick bauen (Name frei wählbar, je Freund ein eigener Stick):
./web.sh stick --name freund-max --output /media/$USER/STICK --runtime-cache ~/ugin-runtimes
# Ohne --coordinator trägt der Builder die Heimnetzadresse dieses PCs und
# <rechnername>.local mit Port 8444 ein.
```

Das Erstellen ist zugleich die **einmalige Freigabe** dieses Sticks: er bekommt
einen eigenen, jederzeit widerrufbaren Schlüssel. Auf dem Stick liegen:

```
UGIN-Worker/
  start-windows.bat  start-macos.command  start-linux.sh  LIESMICH.txt
  config/stick.json       # Stick-Name, Schlüssel, Adresse(n) von UGIN
  config/coordinator.pem  # Zertifikat des Haupt-PCs (fest eingetragen)
  app/ugin/               # UGIN-Code
  runtime/<system>/       # portables Python + PyTorch (CPU)
```

### Was am PC des Freundes passiert

- Start per Doppelklick (Windows), Rechtsklick → Öffnen (macOS) oder
  `sh start-linux.sh` (Linux). **Kein Autostart**, nichts wird installiert.
- Der Stick meldet sich („hallo, ich bin da“) mit Betriebssystem, Prozessor,
  Kernzahl, RAM und GPU. Er sendet keinen Rechner- oder Benutzernamen.
- Er rechnet nur Trainingsaufträge von UGIN, mit höchstens ≈ 50 % CPU und
  50 % RAM, und pausiert bei 90 °C, wo ein Sensor lesbar ist. macOS hat keinen
  lesbaren Sensor; unter Windows braucht der Sensor oft Administratorrechte.
  Ohne lesbaren Sensor gibt es keine Pause.
- Arbeitsdateien liegen nur in einem eigenen Temp-Ordner (`ugin-stick-<name>-<zufall>`).
  Ältere Zwischenstände werden nach dem Hochladen gelöscht, der Ordner nach
  jedem Auftrag und beim Beenden. Unter Linux bleibt außerdem eine leere
  Sperrdatei `/tmp/ugin-compute-<uid>.lock` zurück. Sie ist eine gemeinsame
  Sperre (ein Training zur Zeit) und lässt sich nicht gefahrlos löschen; sie
  enthält nichts.
- Verbindung nur über HTTPS, und nur zum fest eingetragenen Zertifikat des
  Haupt-PCs (Pinning).

### Laufender Austausch („es geht nichts verloren“)

| Ereignis | Verhalten |
|---|---|
| Training läuft | Der Stick speichert alle 20 s einen Zwischenstand. Jeder neue Stand und die Lernkurve gehen sofort an UGIN. UGIN prüft jeden Upload, bevor er gespeichert wird: Größe passend zum Modell, unkomprimiertes Archiv, richtige Schrittzahl, Architektur (alle Gewichte mit richtiger Form), Trainingseinstellungen, Daten, Optimierer, keine NaN. Die Lernkurve muss vollständige, endliche Werte haben. Pro Auftrag läuft höchstens ein Upload gleichzeitig, und es bleibt mindestens 1 GB Platz frei. |
| Stick abgezogen / PC aus / Absturz | Der Auftrag läuft nach 30 s ohne Lebenszeichen ab. Der nächste Stick bekommt ihn **mit** dem letzten Zwischenstand und rechnet exakt weiter. Der Trainingsprozess auf dem Freundes-PC endet mit, auch wenn er gerade angehalten ist (Drosselung oder Pause): unter Linux per SIGKILL als Elternsignal, unter macOS über einen Wächterprozess, unter Windows über ein Job-Objekt. Kurze Netzaussetzer bis 15 s überbrückt der Stick, ohne den Auftrag abzugeben. |
| Strg+C | Der zuletzt gespeicherte Stand wird hochgeladen, der Auftrag sofort zurückgegeben (keine 30 s Wartezeit). Fenster schließen wirkt wie Abziehen. |
| Auftrag fertig | Ergebnis-Checkpoint wird hochgeladen und geprüft; UGIN bewertet ihn **selbst**. |
| Ein Stick gibt einen Auftrag zurück | Derselbe Stick bekommt ihn 60 s lang nicht wieder, nach 3 Rückgaben gar nicht mehr. Andere Sticks und der Haupt-PC können ihn weiterrechnen; ein einzelner schlechter Rechner lässt also keinen Auftrag scheitern. |
| Stick hält einen Auftrag, liefert aber nichts | Kommt 120 s lang kein neuer Zwischenstand, zieht der Haupt-PC den Auftrag zurück und rechnet ab dem letzten Stand selbst weiter. |

Belegt mit einem echten Test (`tests/test_sticks021.py`, `PulledStickTests`):
Zwei aus dem Builder erzeugte Stick-Ordner laufen gegen das echte TLS-Gateway.
Stick A wird mit Strg+C beendet, neu gestartet und dann hart beendet (SIGKILL,
wie Abziehen). Stick B rechnet fertig. Die End-Gewichte, der Optimierer- und
der Zufallszustand sind **bitgleich** mit einem ununterbrochenen Lauf. Die
Lernkurve ist lückenlos (Schritte 1–400), und kein Prozess bleibt übrig.

### Wie UGIN die Sticks nutzt

Die Selbstverbesserung (`python -m ugin.selfimprove cycle`) prüft am
Zyklusbeginn, ob Sticks online sind (gemeldet in den letzten 90 s). Wenn ja:

- Die Referenz- und Experimentläufe des Zyklus werden als Aufträge angeboten,
  in umgekehrter Reihenfolge. Die Sticks arbeiten vom Ende der Liste, der
  Haupt-PC vom Anfang; sie treffen sich in der Mitte.
- Erreicht der Haupt-PC einen Lauf, nimmt er das fertige Stick-Ergebnis,
  wartet auf einen Stick, der noch daran rechnet, oder zieht den Auftrag
  zurück und rechnet selbst weiter, ab dem letzten hochgeladenen Stand.
- **Bewertung, Auswahl und Annahme bleiben auf dem Haupt-PC.** Die
  Bestätigungsläufe mit frischen Seeds werden **nie** an Sticks gegeben, und
  der frische Audit-Satz verlässt den Haupt-PC nie. Ein manipulierter Stick
  kann deshalb allein keine Änderung durchsetzen.
- Bei Stopp durch dich werden alle offenen Stick-Aufträge zurückgezogen.
- Ohne Sticks: alles wie bisher, nur lokal. `--no-sticks` schaltet es ab.

Sticks erhalten die Trainingsdatei des Zyklus. Sie enthält synthetische
Aufgaben, auch den Validierungs- und den versiegelten Teil, aber keine
persönlichen Daten.

### Sticks verwalten

- Website → „Mehr“ → USB-Sticks „verwalten“: angemeldete Sticks (online/offline, System,
  Kerne, RAM, GPU), laufende Aufträge mit Fortschritt, Sperren mit frischem Code.
- Terminal: `./web.sh sticks` (Übersicht), `./web.sh revoke freund-max` (sperren).
  Beim Sperren geht ein laufender Auftrag zurück in die Warteschlange. Jeder
  Auftrag, zu dem dieser Stick etwas beigetragen hat, beginnt von vorn, auch
  wenn ein anderer Stick inzwischen darauf aufgebaut hat. Zwischenstände,
  Lernkurven und noch nicht übernommene Ergebnisse werden verworfen. Bereits
  übernommene Läufe erkennt man an `stick` in ihrem `result.json`.
- Die Sticks vertrauen genau dem Zertifikat `UGINDATA/web/cert.pem`. Wird es
  gelöscht und neu erzeugt, müssen die Sticks neu gebaut werden.
- Ein Stick bekommt nur Aufträge, wenn sein Trainer-Code genau dem aktuellen
  Code von UGIN auf der Platte entspricht (Prüfsumme der Trainingsmodule, bei
  jeder Auftragsvergabe neu berechnet; das Gateway muss nach einem Update
  nicht neu gestartet werden). Nach einem UGIN-Update meldet ein alter Stick
  „Software … älter als UGIN“ und muss neu gebaut werden. So
  gilt kein Ergebnis aus veralteter Software als das angefragte Verfahren.

## Downloads für die Stick-Laufzeiten (brauchen deine Zustimmung)

`fetch-runtimes` lädt je Betriebssystem ein portables Python 3.12.7 und
PyTorch (CPU) mit numpy:

| System | Python-Quelle | PyTorch | ca. Download | ca. auf dem Stick |
|---|---|---|---|---|
| Linux x86_64 | python-build-standalone 20241016 (GitHub, astral-sh) | 2.14.1+cpu (download.pytorch.org) | 230 MB | 900 MB |
| Windows x64 | python.org „embeddable“ 3.12.7 | 2.14.1+cpu (download.pytorch.org) | 230 MB | 1000 MB |
| macOS Apple Silicon (ab macOS 14) | python-build-standalone 20241016 | 2.14.1 (PyPI) | 100 MB | 350 MB |
| macOS Intel | python-build-standalone 20241016 | 2.2.2 (PyPI, letzte Intel-Version) | 180 MB | 600 MB |

Zusammen etwa 0,75 GB Download und rund 3 GB auf dem Stick. Einzelne
Systeme lassen sich mit `--platform` auswählen. Die Mengen sind Schätzungen;
genau wird erst beim Download gemessen.

## Grenzen (ehrlich)

- **Getestet** sind hier Linux und der macOS-Wächter als POSIX-Funktion. Die
  Windows- und macOS-Starter und -Laufzeiten konnten mangels Geräten nicht auf
  echten Rechnern geprüft werden. Unter Windows braucht PyTorch die
  Visual-C++-Laufzeit; auf den meisten PCs ist sie vorhanden. macOS Intel nutzt das
  ältere PyTorch 2.2.2 (ungetestet).
- **Reichweite:** Ein Stick erreicht UGIN nur, wenn der Haupt-PC von dort aus
  erreichbar ist. Im eigenen Heimnetz geht das sofort, beim Freund zu Hause nicht.
- Ein langsamer Freundes-PC kann einen Zyklus verlängern: Der Haupt-PC wartet
  auf einen Lauf, solange ein Stick ihn aktiv rechnet und Fortschritt liefert
  (begrenzt durch das Zyklusbudget).
- UGIN prüft Form, Größe, Einstellungen und Endlichkeit jedes Stick-Ergebnisses,
  kann aber nicht nachrechnen, ob ein Stick ehrlich trainiert hat. Ein
  manipulierter Stick könnte gefälschte Gewichte liefern und so die Auswahl
  beeinflussen. Übernommen wird eine Änderung trotzdem nur nach lokalen
  Bestätigungsläufen mit frischen Seeds und einem Audit-Satz, den kein Stick
  je sieht.
- Mehr als vier Angreifer-Adressen im selben Netz könnten die 32
  Verbindungsplätze des Gateways füllen. Sticks geben ihre Aufträge dann
  zurück, und der Haupt-PC rechnet selbst weiter; Daten gehen dabei nicht
  verloren.

## Offene Entscheidung: Erreichbarkeit aus dem Internet

Für die Website von unterwegs und für Sticks beim Freund zu Hause muss der
Haupt-PC aus dem Internet erreichbar sein. Möglichkeiten (nichts davon ist eingerichtet):

1. **Tailscale o. ä. (empfohlen):** privates VPN, kein offener Port am Router.
   Auf dem iPad die App installieren; der Freundes-PC bräuchte allerdings
   ebenfalls den Client, oder ein „Funnel“ nur für Port 8444.
2. **Portweiterleitung am Router** für 8443/8444 (+ dynamisches DNS): direkt,
   aber die Anmeldeseite ist dann öffentlich sichtbar (Passwort + 2. Faktor +
   Sperre schützen trotzdem).

Dafür ist deine ausdrückliche Entscheidung nötig. Bis dahin gilt nur das Heimnetz.
