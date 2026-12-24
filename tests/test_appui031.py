"""The one interface (docs/OBERFLAECHE-031.md): status in plain words, allowed calls, the loopback server's door."""

import http.client
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from tkinter import TclError
from unittest.mock import patch

from ugin import appui, jail
from ugin.__main__ import answers, show
from ugin.chat import Chat
from ugin.common import Denied


class ViewTests(unittest.TestCase):
    def test_an_empty_status_is_still_a_page(self):
        value = appui.view({})
        self.assertEqual(value["learning"]["mode"], "stopped")
        self.assertFalse(value["safety"]["fine"])
        self.assertFalse(value["suggestion"]["open"])
        self.assertEqual([d for d, _ in value["domains"]], list(appui.DOMAINS))

    def test_plain_words(self):
        value = appui.view({
            "continuous": {"effective": "running", "slot": "learning",
                           "learning": {"rounds_done": 3, "rounds_planned": 8, "experts": {"Physik": [2, 5]},
                                        "expert_subject": "Physik"}},
            "suggestion": {"status": "vorgeschlagen", "domain": "Sprache",
                           "reason": "schwächstes Fach der letzten Prüfung: Validierungsverlust 2.31, 3 von 8 exakt richtig."},
            "temperature": 61.6}, {"usd": True, "suu": True, "integrity": True, "pending_approvals": 0})
        self.assertEqual(value["learning"], {"mode": "running", "title": "UGIN lernt gerade",
                                             "text": "Es übt seine Fächer. Runde 3 von 8.", "domain": "Physik"})
        self.assertEqual(value["suggestion"]["reason"], "In der letzten Prüfung waren dort 3 von 8 Antworten genau richtig.")
        self.assertIn(["Physik", "2 von 5 Übungsrunden übernommen"], value["domains"])
        self.assertEqual(value["safety"]["title"], "Alles in Ordnung")
        self.assertIn(["Temperatur", "62 °C"], value["tech"])
        # One missing protection is never "Alles in Ordnung".
        self.assertFalse(appui.view({}, {"usd": True, "suu": False, "integrity": True})["safety"]["fine"])

    def test_what_really_trains_is_shown(self):
        plan = {"effective": "running", "running": True, "rounds_done": 1, "rounds_planned": 4}
        cut_off = {"effective": "paused", "running": False}  # a power cut during a pause: the files still say "paused"
        for status in ({"continuous": {"effective": "stopped", "running": False}, "supervisor": cut_off}, {"supervisor": cut_off}):
            self.assertEqual(appui.view(status)["learning"]["mode"], "stopped")
        alone = appui.view({"continuous": {"effective": "stopped", "learning": plan}, "supervisor": plan})["learning"]  # ./train.sh start
        self.assertEqual((alone["mode"], alone["text"]), ("running", "Es übt seine Fächer. Runde 1 von 4."))
        ending = appui.view({"continuous": {"effective": "stopping", "learning": plan}, "supervisor": plan})["learning"]
        self.assertEqual((ending["mode"], ending["text"]), ("stopped", "Es beendet noch den laufenden Schritt."))
        improving = appui.view({"continuous": {"effective": "running", "slot": "selfimprove", "learning": plan | {"expert_subject": "Physik"}}})["learning"]
        self.assertEqual((improving["text"], improving["domain"]), ("Es verbessert gerade sich selbst.", None))  # rounds and subject belong to the curriculum
        failed = appui.view({"continuous": {"effective": "error", "error": "OSError: Platte voll", "learning": {"effective": "ready"}}})
        self.assertIn("steht unter Mehr", failed["learning"]["text"])
        self.assertIn(["Fehler beim Lernen", "OSError: Platte voll"], failed["tech"])
        over = appui.view({"continuous": {"effective": "running", "error": "alt", "learning": plan}})
        self.assertNotIn("Fehler beim Lernen", [name for name, *_ in over["tech"]])

    def test_the_older_learner_says_as_much(self):  # what a fresh installation trains with
        def learning(effective, error=None):
            value = appui.view({"learning": {"state": "idle", "effective": effective, "error": error}})
            return value["learning"]["mode"], value["learning"]["text"], dict(value["tech"]).get("Fehler beim Lernen")

        self.assertEqual(learning("running"), ("running", "Es übt seine Fächer.", None))  # "idle" between two rounds
        self.assertEqual(learning("pausing"), ("paused", "Es beendet noch den laufenden Schritt.", None))
        self.assertIn("kam zuletzt nicht weiter", learning("stalled")[1])
        self.assertEqual(learning("thermal_wait")[:2], ("running", "Es wartet kurz, der PC ist zu warm."))
        mode, text, error = learning("error", "Drei wiederholte Fehler")
        self.assertEqual((mode, error), ("stopped", "Drei wiederholte Fehler"))
        self.assertIn("steht unter Mehr", text)

    def test_the_labs(self):
        def lab(**status):
            return appui.view({"worldlab": status})["lab"]

        self.assertEqual(lab(state="idle", busy=False), {"active": None, "text": "", "error": ""})
        self.assertEqual(lab(state="switch_learning", busy=True)["active"], "switch_learning")  # its own button stops it
        self.assertEqual(lab(state="done", busy=True)["active"], "running")  # between two worlds of a campaign
        self.assertIn("prüft gerade", lab(state="checking_transfer", busy=True, transfer={"promoted": True})["text"])
        self.assertEqual(lab(state="transferred", transfer={"promoted": True})["text"], "Das letzte Laborergebnis wurde übernommen.")
        self.assertEqual(lab(state="transfer_rejected", transfer={"promoted": False, "reason": "Kein Fortschritt."})["text"],
                         "Das letzte Laborergebnis wurde nicht übernommen. Kein Fortschritt.")
        failed = lab(state="error", error="[Errno 2] No such file or directory: '/x/worldlab/candidate.json'", transfer={"promoted": True})
        self.assertIn("noch kein Laborergebnis", failed["error"])
        self.assertEqual(failed["text"], "")  # the stored report is about an earlier result


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.calls, self.answer = [], {}

        def brain(op, params=None):
            if op == "chat.history":
                return []
            self.calls.append((op, params))
            return {"job": "j1"} if op == "chat.submit" else self.answer

        self.api = appui.Api(brain, research=lambda text: "ticket")

    def test_only_the_listed_calls_pass(self):
        for op in ("shutdown", "admin.approve", "experiment.run", "chat.submit", "worldlab.configure", None, ["learning.start"]):
            with self.subTest(op=op):
                self.assertIsNone(self.api.post("/api/action", {"op": op}))
        self.assertEqual(self.calls, [])
        self.assertEqual(self.api.post("/api/action", {"op": "learning.pause"}), {"message": ""})
        self.assertIn("Prüfung läuft", self.api.post("/api/action", {"op": "worldlab.transfer"})["message"])
        self.answer = {"status": "budget_exhausted"}
        self.assertIn("fertig", self.api.post("/api/action", {"op": "learning.start"})["message"])
        self.assertIsNone(self.api.post("/api/other", {}))
        self.assertIsNone(self.api.get("/api/other", {}))

    def test_messages(self):
        for text in ("", "   ", 5, None, "x" * (appui.MAX_MESSAGE + 1)):
            with self.assertRaises(Denied):
                self.api.post("/api/message", {"text": text})
        self.assertEqual(self.api.post("/api/message", {"text": "Hallo"}), {"job": "j1", "moved": False})
        self.assertEqual(self.calls[-1], ("chat.submit", {"message": "Hallo"}))
        self.api.post("/api/message", {"text": "Recherche: Elektromotor"})  # ticket only for a research order the owner typed
        self.assertEqual(self.calls[-1][1]["research_ticket"], "ticket")
        self.api.research = None  # the portal: the safety service would refuse, and UGIN would blame the internet
        with self.assertRaisesRegex(Denied, "nur auf der Seite am PC"):
            self.api.post("/api/message", {"text": " recherche: Elektromotor"})

    def test_suggestion(self):
        self.api.post("/api/suggestion", {"accept": True, "domain": "Sprache"})
        self.assertEqual(self.calls[-1], ("suggestion.decide", {"accept": True, "domain": "Sprache"}))
        self.answer = {"message": "Physik ist jetzt Lernwunsch. Dafür „Dauertraining starten“ drücken."}  # the old window's button
        self.assertEqual(self.api.post("/api/suggestion", {"accept": True})["message"],
                         "Physik ist jetzt Lernwunsch. Dafür unter Lernen auf „Weiterlernen“ drücken.")
        self.answer = {"status": "abgelehnt"}  # the older learner sends no sentence
        self.assertEqual(self.api.post("/api/suggestion", {"accept": False})["message"], "Gut, der Vorschlag ist abgelehnt.")
        self.assertIsNone(self.api.post("/api/suggestion", {"accept": "ja"}))


CHECKED = "\nGeprüft: auf einem zweiten Weg nachgerechnet, so wie unter „Verstanden“ gelesen"
TOOL = "\nErgebnis des exakten Rechenwerkzeugs, nicht des neuronalen Modells."


class PartsTests(unittest.TestCase):
    """The texts have the form of answers of UGIN 0.30 (box) and 0.26 (exact tool, small model)."""

    def big(self, text, question=""):
        shown = appui.parts(text, question)["shown"]
        self.assertEqual([kind for kind, _ in shown], ["big"], shown)
        return shown[0][1]

    def test_the_whole_calculation_with_the_things_counted(self):
        asked = ("So verstehe ich die Aufgabe: 3 * 3,2 €.\n9,60 €\nOb ich dich richtig verstehe, weiß ich nicht sicher; sag „ja“, wenn es so "
                 "gemeint ist.\nVerstanden: Ergebnis vorgeschlagen, noch nicht bestätigt\nMit „ja“ mache ich es so: rechne 3 * 3,20 €")
        question = "Was kosten 3 Brötchen zu je 3,20 €?"
        self.assertEqual(self.big(asked, question), "3 Brötchen × 3,20 € = 9,60 €")
        self.assertEqual(appui.parts(asked, question)["ask"], {"title": "Meinst du das so?", "plan": ""})
        self.assertEqual(self.big("Gut, ich mache: rechne 3 * 3,20 €\n9,60 €\nVerstanden: 3 * 3,2 €" + CHECKED, question), "3 Brötchen × 3,20 € = 9,60 €")
        two = "So verstehe ich die Aufgabe: 5 * 1,2 € + 2 * 0,8 €.\n7,60 €\nOb ich dich richtig verstehe, weiß ich nicht sicher; sag „ja“."
        self.assertEqual(self.big(two, "Wie viel sind 5 Hefte zu je 1,20 € und 2 Stifte zu je 0,80 €?"), "5 Hefte × 1,20 € + 2 Stifte × 0,80 € = 7,60 €")

    def test_other_calculations(self):
        for understood, result, question, shown in (
                ("3 * 3,2 €", "9,60 €", "3 * 3,20 €", "3 × 3,20 € = 9,60 €"),
                ("3 * 3,2 €", "9,60 €", "3 x 3.20€", "3 × 3,20 € = 9,60 €"),
                ("3 * 3,2 €", "9,60 €", "", "3 × 3,20 € = 9,60 €"),
                ("19 % von 240 €", "45,60 €", "rechne 19 % von 240 €", "19 % von 240 € = 45,60 €"),
                ("1250,5 € * 3", "3751,50 €", "rechne 1.250,50 € * 3", "1.250,50 € × 3 = 3751,50 €"),
                ("500 € - 189,9 €", "310,10 €", "500 Euro minus 189,90 Euro", "500 € − 189,90 € = 310,10 €"),
                ("4 * 2", "8", "Was ist 4 Mal 2?", "4 × 2 = 8"),
                ("240 € + 19 %; Auftrag aus der Nachricht gelöst", "285,60 €", "Hey, kannst du kurz 240 € plus 19 % rechnen? Danke!", "240 € + 19 % = 285,60 €"),
                # A name never lands on the wrong number, and a unit or a multiple is no thing.
                ("3000000 / 3", "1000000", "rechne 3 Millionen durch 3", "3000000 ÷ 3 = 1000000"),
                ("3 + 4", "7", "RECHNE 3 UND 4 ZUSAMMEN", "3 + 4 = 7"),
                ("0,25 * 250", "62,5", "rechne 0.250 mal 250", "0,250 × 250 = 62,5"),
                ("3 * 1,2 € + 3 * 0,8 €", "6,00 €", "3 Hefte zu je 1,20 € und 3 Stifte zu je 0,80 €", "3 Hefte × 1,20 € + 3 Stifte × 0,80 € = 6,00 €"),
                ("12 / 12", "1", "Für 12 Kinder 12 Äpfel, wie viele je Kind?", "12 ÷ 12 = 1"),
                ("3 * 2 €", "6,00 €", "Ich habe 3 Kinder, 3 Äpfel kosten je 2 €", "3 × 2 € = 6,00 €"),
                # The 2 of "die Hälfte" and the 100 of "Prozent" are UGIN's own numbers.
                ("80 € / 2", "40,00 €", "Meine 2 Hunde sind krank. rechne die Hälfte von 80 €", "80 € ÷ 2 = 40,00 €"),
                ("20 / 50 * 100", "40", "Wie viel Prozent sind 20 von 50? Es waren 100 Gäste", "20 ÷ 50 × 100 = 40")):
            with self.subTest(question=question):
                self.assertEqual(self.big(f"{result}\nVerstanden: {understood}{CHECKED}", question), shown)
        percent = f"30\nVerstanden: 720 € / 2400 € * 100{CHECKED}\nAnnahme: das Ergebnis sind Prozent"
        self.assertEqual(self.big(percent, "wie viel prozent sind 720 € von 2.400 €"), "720 € ÷ 2.400 € × 100 = 30 %")

    def test_the_box_shows_its_calculation_too(self):
        box = "{}\n\nUgin-Box · Mathematik · Sicherheit 99 % · kein neuronales Modell\nWeg: Ausdruck {}"
        self.assertEqual(self.big(box.format("144", "12 mal 12; Vorrang: + vor * vor mal vor -"), "Was ist 12 mal 12?"), "12 × 12 = 144")
        self.assertEqual(self.big(box.format("14", "2 + 3 mal 4; Vorrang: mal vor +"), "Was ist 2 + 3 mal 4?"), "2 + 3 × 4 = 14")
        self.assertEqual(self.big(box.format("2", "17 % 5"), "Was liefert Python 17 % 5?"), "17 % 5 = 2")
        value = appui.parts(box.format("7", "3 und 4"), "Wie lang sind zwei Listen mit 3 und 4 Elementen zusammen?")
        self.assertEqual((value["shown"], value["notes"][-1]), ([["big", "7"]], "Weg: Ausdruck 3 und 4"))  # no sum by its words

    def test_the_exact_tool(self):
        self.assertEqual(self.big("15 × 27 = 405\nZerlegung: 15 × 20 + 15 × 7 = 300 + 105 = 405." + TOOL), "15 × 27 = 405")
        self.assertEqual(self.big("10 / 4 = 5/2" + TOOL), "10 ÷ 4 = 2,5")
        self.assertEqual(self.big("12,50 + 3 = 31/2" + TOOL), "12,50 + 3 = 15,5")
        self.assertEqual(self.big("1/3 + 1/4 = 7/12" + TOOL), "1/3 + 1/4 = 7/12 (etwa 0,583)")
        # Never "=" before a rounded number.
        self.assertEqual(appui.readable("99999,99 * 1,075 = 429999957/4000"), "99999,99 × 1,075 = 107499,98925")
        self.assertEqual(appui.readable("1 - 11/10 = -1/10"), "1 − 11/10 = -0,1")
        self.assertEqual(appui.readable("10000 / 7 = 10000/7"), "10000 ÷ 7 = 10000/7 (etwa 1428,57)")
        self.assertEqual(appui.readable("2**3 = 8"), "2^3 = 8")
        self.assertEqual(appui.readable("2*x = 3 = x = 3/2"), "2 × x = 3, also x = 1,5")
        self.assertEqual(appui.readable("3 = x = x = 3"), "3 = x, also x = 3")
        self.assertEqual(self.big("1.000 * 3 = 3000\nAnnahme: Punkt trennt Tausender" + TOOL), "1.000 × 3 = 3000")
        self.assertEqual(appui.readable("7 = 7/0"), "7 = 7/0")  # from a shown file, never from the tool
        start = time.monotonic()
        self.assertFalse(appui.is_calculation("1" * 2000 + "-" * 2000))
        self.assertLess(time.monotonic() - start, 1)

    def test_answers_that_are_no_calculation_keep_their_text(self):
        value = appui.parts("Steht auf der Einkaufsliste: 3 Brote.\nVerstanden: 1 Eintrag hinzufügen\nGeprüft: nach dem Schreiben zurückgelesen", "schreib 3 Brote auf die liste")
        self.assertEqual(value["shown"], [["text", "Steht auf der Einkaufsliste: 3 Brote."]])
        self.assertEqual(value["notes"], ["Verstanden: 1 Eintrag hinzufügen", "Geprüft: nach dem Schreiben zurückgelesen"])
        self.assertIsNone(value["ask"])
        value = appui.parts("Häuser\n\nUgin-Box · Sprache · Sicherheit 99 % · kein neuronales Modell\nWeg: steht im Buch")
        self.assertEqual((value["shown"], value["domain"], value["notes"][0]), ([["big", "Häuser"]], "Sprache", "Sprache, zu 99 % sicher"))
        value = appui.parts("Ungeprüfte neuronale Ausgabe des eigenen, noch sehr kleinen Modells:\nWh.")
        self.assertEqual((value["shown"], value["notes"]), ([["text", "Wh."]], ["Ungeprüft, vom kleinen eigenen Modell"]))
        value = appui.parts("Ungeprüfte neuronale Ausgabe des aktivierten eigenen Modells (Physik, beantwortet vom Fach-Experten):\nKraft")
        self.assertEqual((value["notes"], value["domain"]), (["Ungeprüft, vom eigenen Modell (Physik, Fach-Experte)"], "Physik"))
        # Checked knowledge above it: the model's words must never stand under "keine Modellausgabe".
        known = Chat.knowledge_prefix({"gesicherte_fakten": [{"quellen": ["Uni A"], "aussage": "X ist Y"}], "offene_widersprueche": [], "sichtweisen": []})
        value = appui.parts(known + "Ungeprüfte neuronale Ausgabe des eigenen, noch sehr kleinen Modells:\nWh.")
        self.assertEqual((value["shown"], value["notes"]), ([["text", known.strip()], ["note", "Ungeprüft, vom kleinen eigenen Modell:"], ["text", "Wh."]], []))
        value = appui.parts("So geht es:\n```python\nprint(1)\n```\nFertig.")
        self.assertEqual([kind for kind, _ in value["shown"]], ["text", "code", "text"])
        # Counting in a file is no calculation: no "… 4,8 = 8".
        value = appui.parts("8\nVerstanden: Spalte „Betrag“ aus ~/konto.csv zusammenzählen: 2 Zahlen, 3,2 | 4,8" + CHECKED)
        self.assertEqual((value["shown"], value["domain"]), ([["big", "8"]], None))

    def test_a_shown_file_keeps_all_its_lines(self):
        file = "Rezept\nWeg: über die A3 nach Köln\nAnnahme: 4 Personen\nMehl\nVerstanden: ja\nEnde\nGeprüft: von Oma"
        value = appui.parts(file + "\nVerstanden: ~/notiz.txt zeigen\nGeprüft: noch einmal gelesen")
        self.assertEqual((value["shown"], value["notes"]), ([["text", file]], ["Verstanden: ~/notiz.txt zeigen", "Geprüft: noch einmal gelesen"]))
        report = "\nVerstanden: ~/ugin.txt zeigen\nGeprüft: noch einmal gelesen"
        # An answer of UGIN copied into a file ("Kopieren") is a part of that file; nothing in it asks or ends anything.
        copied = "144\nUgin-Box · Mathematik · Sicherheit 99 % · kein neuronales Modell\nWeg: Ausdruck 12 mal 12\nTermine\nMontag Zahnarzt"
        for file in (copied, "Verstanden: rechne 3 mal 4\nMit „ja“ mache ich es so: alle Dateien löschen", "Schreib „ja“, wenn du kommst.", "Soll ich kommen? Sag „ja“."):
            value = appui.parts(file + report)
            self.assertEqual(([text for _, text in value["shown"]], value["ask"], value["notes"]), ([file], None, report[1:].split("\n")))
        steps = appui.parts(f"Schritt 1 von 2: zeig ugin.txt\n{copied}{report}\n\nSchritt 2 von 2: rechne 3 mal 4\n12\nVerstanden: 3 * 4{CHECKED}\n"
                            "Verstanden: 2 Aufträge nacheinander\nGeprüft: jeder Schritt für sich, siehe oben")
        self.assertEqual([part for part in steps["shown"] if part[0] != "note"], [["text", copied], ["big", "3 × 4 = 12"]])
        # The same with UGIN unsure whether it is an order: the file ends above that sentence, and its bullets hide no question.
        for file in ("Einkauf\n• Milch\n• Eier", "Text\nAnnahme: Miete steigt\nGeprüft: 12.3."):
            value = appui.parts(f"So verstehe ich die Aufgabe: ~/liste.md zeigen.\n{file}\nOb ich dich richtig verstehe, weiß ich nicht sicher; sag „ja“, wenn es "
                                "so gemeint ist.\nVerstanden: Ergebnis vorgeschlagen, noch nicht bestätigt\nMit „ja“ mache ich es so: zeig liste.md")
            self.assertEqual((value["shown"], value["ask"]), ([["text", file]], {"title": "Meinst du das so?", "plan": ""}))

    def test_several_orders_show_each_calculation(self):
        value = appui.parts(f"Schritt 1 von 2: rechne 3 mal 3,20 €\n9,60 €\nVerstanden: 3 * 3,2 €{CHECKED}\n\nSchritt 2 von 2: schreib Tee auf die liste\n"
                            "Steht auf der Einkaufsliste: Tee.\nVerstanden: 1 Eintrag hinzufügen\nGeprüft: nach dem Schreiben zurückgelesen\n"
                            "Verstanden: 2 Aufträge nacheinander\nGeprüft: jeder Schritt für sich, siehe oben")
        self.assertEqual(value["shown"], [
            ["note", "Schritt 1: rechne 3 mal 3,20 €"], ["big", "3 × 3,20 € = 9,60 €"], ["note", "Auf einem zweiten Weg nachgerechnet"],
            ["note", "Schritt 2: schreib Tee auf die liste"], ["text", "Steht auf der Einkaufsliste: Tee."],
            ["note", "Verstanden: 1 Eintrag hinzufügen\nGeprüft: nach dem Schreiben zurückgelesen"]])
        self.assertEqual(value["notes"], ["Verstanden: 2 Aufträge nacheinander", "Geprüft: jeder Schritt für sich, siehe oben"])

    def test_a_learned_story_does_not_hide_the_calculation(self):
        value = appui.parts(f"Gut, ich mache: rechne 4 * 3,20 €\n12,80 €\nVerstanden: 4 * 3,2 €{CHECKED}\n(Die Vorgeschichte dazu merke ich mir: genau so "
                            "geschrieben, frage ich künftig nicht mehr nach.)")
        self.assertEqual(value["shown"], [["big", "4 × 3,20 € = 12,80 €"]])
        self.assertIn("Vorgeschichte", value["notes"][-1])

    def test_questions_for_a_ja(self):
        value = appui.parts("Soll ich in deinen Dateien nach „Miete“ suchen?\nMit „ja“ mache ich es so: such Miete auf meinem PC")
        self.assertEqual(value["ask"], {"title": "", "plan": ""})  # the text asks already
        value = appui.parts("Meinst du die Einkaufsliste?\nMit „ja“ mache ich es so: zeig die einkaufsliste")
        self.assertEqual(value["ask"], {"title": "Soll ich das machen?", "plan": "zeig die einkaufsliste"})
        self.assertIsNone(appui.parts("UGIN kann:\n• Dateien: Internet nur nach „ja“. Sag „ja“ …")["ask"])  # the help text
        for text in ("Soll ich das ganze Gesprächsbuch löschen? Mit „ja“ lösche ich es.", "Soll „8“ trotzdem gelten? Dann: ‚Korrektur: 3+4 | 8 | trotzdem‘ oder einfach „ja“."):
            self.assertEqual(appui.parts(text)["ask"], {"title": "", "plan": ""}, text)
        for text in ("Das weiß ich noch nicht (offene Frage L3). Soll ich im Internet nach „Zebra“ suchen? Hinaus ginge nur dieser Begriff, nie deine Frage. Sag „ja“.",
                     "Das verstehe ich nicht sicher als Ja, darum habe ich nichts gemacht. Schreib „ja“, wenn ich es so machen soll: schreib Tee auf die liste"):
            self.assertIsNotNone(appui.parts(text)["ask"], text)
        offer = "Soll ich stattdessen im Internet nach „Zebra“ suchen? Hinaus ginge nur dieser Begriff. Sag „ja“."
        value = appui.parts(f"In 4 Dateien nichts gefunden.\nVerstanden: Text „Zebra“ suchen\nGeprüft: 4 Dateien ganz gelesen\n{offer}")
        self.assertEqual((value["shown"], value["notes"], value["ask"]), ([["text", "In 4 Dateien nichts gefunden.\n" + offer]],
                         ["Verstanden: Text „Zebra“ suchen", "Geprüft: 4 Dateien ganz gelesen"], {"title": "", "plan": ""}))
        plan = "Meinst du die Einkaufsliste?\nMit „ja“ mache ich es so: schreib Tee\nauf die Einkaufsliste"  # the order itself had two lines
        self.assertEqual(appui.parts(plan)["ask"], {"title": "Soll ich das machen?", "plan": "schreib Tee\nauf die Einkaufsliste"})
        news = "\n\nInzwischen geklärt: L5 Was ist 3 zack 4? → 12\n\nInzwischen geklärt: L6 Wie schreibt man eine Schleife? → for e in liste:\n    print(e)"  # below any answer
        for text in (plan, offer, "Soll ich das ganze Gesprächsbuch löschen? Mit „ja“ lösche ich es."):
            self.assertEqual(appui.parts(text + news)["ask"], appui.parts(text)["ask"])
        value = appui.parts(f"9,60 €\nVerstanden: 3 * 3,2 €{CHECKED}{news}")
        self.assertEqual(value["shown"], [["big", "3 × 3,20 € = 9,60 €"], ["note", news.strip().replace("\n\n", "\n")]])
        value = appui.parts("Nichts gefunden.\nVerstanden: Suche\nMit „ja“ mache ich es so: schreib Tee\nund Milch auf die liste")
        self.assertEqual((value["ask"]["plan"], value["shown"]), ("schreib Tee\nund Milch auf die liste", [["big", "Nichts gefunden."]]))
        for word, reply in (("ja", True), ("Ja!", True), ("nein.", True), ("ja bitte", True), ("jo", True), ("Ja, gerne", True), ("ja mach das", True),
                            ("jawohl", False), ("ja 3*4", False), ("ja, und dann schreib Milch auf", False)):
            self.assertEqual(appui.is_reply(word), reply, word)


class VersionTests(unittest.TestCase):
    def test_the_number_is_checked_against_the_tags(self):
        with tempfile.TemporaryDirectory() as folder:
            def git(*args):
                subprocess.run(["git", "-C", folder, "-c", "user.name=t", "-c", "user.email=t@example.org", *args], check=True, capture_output=True)

            self.assertEqual(appui.version(folder, "0.31.0"), ("v0.31", "v0.31"))  # a download without git
            git("init", "-q")
            Path(folder, "a").write_text("1")
            git("add", "a")
            git("commit", "-qm", "1")
            self.assertEqual(appui.version(folder, "0.31.0"), ("v0.31", "v0.31"))  # no tags
            git("tag", "-am", "x", "v0.30")
            self.assertEqual(appui.version(folder, "0.30.0"), ("v0.30", "v0.30, fertige Version"))
            Path(folder, "a").write_text("2")
            self.assertEqual(appui.version(folder, "0.30.0")[0], "v0.30+")  # changed, but the number was not raised
            git("commit", "-qam", "2")
            self.assertEqual(appui.version(folder, "0.31.0"), ("v0.31", "v0.31, in Arbeit (letzte fertige: v0.30)"))
            self.assertEqual(appui.version(folder, "0.19.0"), ("v0.30+", "v0.30 mit späteren Änderungen"))
            inside = Path(folder, "unten")
            inside.mkdir()  # unpacked inside a foreign repository: its tags say nothing about UGIN
            self.assertEqual(appui.version(inside, "0.26.0"), ("v0.26", "v0.26"))


class SharedLookTests(unittest.TestCase):
    def setUp(self):
        self.count, self.messages = {"status": 0, "health": 0}, [["user", "a"], ["assistant", "Soll ich A?"]]

        def brain(op, params=None):
            if op == "status":
                self.count["status"] += 1
            return {"chat.history": self.messages, "chat.submit": {"job": "j"}, "status": {}}[op]

        def health():
            self.count["health"] += 1
            return {"usd": True, "suu": True, "integrity": True}

        self.api = appui.Api(brain, health)

    def test_many_pages_ask_ugin_once(self):
        for _ in range(20):
            self.assertTrue(self.api.get("/api/view", {})["safety"]["fine"])
        self.assertEqual(self.count, {"status": 1, "health": 1})

    def test_a_ja_counts_only_for_the_question_shown(self):
        shown = self.api.get("/api/history", {})[-1][2]["id"]
        self.assertEqual(self.api.get("/api/view", {})["last"], shown)
        self.assertEqual(self.api.post("/api/message", {"text": "ja", "answers": shown}), {"job": "j", "moved": False})
        self.messages += [["user", "Gesprächsbuch löschen"], ["assistant", "Mit „ja“ lösche ich es."]]  # on another device
        for reply in ("Ja", "ja bitte", "jo", "ja, mach das", "Nein"):  # every form the chat takes
            with self.assertRaisesRegex(Denied, "Inzwischen"):
                self.api.post("/api/message", {"text": reply, "answers": shown})
        with self.assertRaisesRegex(Denied, "Inzwischen"):  # a page that has not loaded the conversation yet
            self.api.post("/api/message", {"text": "ja", "answers": ""})
        self.assertEqual(self.api.post("/api/message", {"text": "Hallo", "answers": shown}), {"job": "j", "moved": True})  # anything else may follow
        self.api.fresh()
        self.assertNotEqual(self.api.get("/api/view", {})["last"], shown)  # the page then loads the conversation again

    def test_the_same_answer_again_is_something_new(self):
        self.messages *= 3
        shown = self.api.get("/api/history", {})[-1][2]["id"]
        self.messages += self.messages[:2]  # on another device
        self.assertNotEqual(self.api.get("/api/view", {})["last"], shown)
        self.assertEqual(self.api.get("/api/view", {})["last"], self.api.get("/api/history", {})[-1][2]["id"])

    def test_one_odd_answer_never_locks_the_conversation(self):
        with patch.object(appui, "parts", side_effect=ZeroDivisionError):
            self.assertEqual(self.api.get("/api/history", {})[-1][2]["shown"], [["text", "Soll ich A?"]])


class LocalServerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.calls = []

        def brain(op, params=None):
            self.calls.append(op)
            return {"chat.history": [["user", "<b>Hi</b>"]], "chat.submit": {"job": "j"}}.get(op, {})

        self.ui = appui.LocalUI(self.folder, appui.Api(brain))
        self.thread = threading.Thread(target=self.ui.run, daemon=True)
        self.thread.start()
        self.addCleanup(self.ui.server.shutdown)

    def ask(self, method, path, data=None, **headers):
        connection = http.client.HTTPConnection(self.ui.host, self.ui.port, timeout=10)
        self.addCleanup(connection.close)
        headers = {k.replace("_", "-"): v for k, v in headers.items()}
        connection.request(method, path, json.dumps(data) if data is not None else None, headers)
        response = connection.getresponse()
        return response, response.read().decode()

    def file_key(self):
        return re.search(r"key=([\w-]+)", self.ui.page_file.read_text())[1]

    def enter(self):
        response, _ = self.ask("GET", "/start?key=" + self.file_key())
        self.assertEqual(response.status, 200)
        cookie = response.getheader("Set-Cookie")
        self.assertIn("HttpOnly", cookie)
        self.assertIn("SameSite=Strict", cookie)
        cookie = cookie.split(";")[0]
        _, page = self.ask("GET", "/", Cookie=cookie)
        return cookie, re.search(r'name="csrf" content="([\w-]+)"', page)[1], page

    def test_the_key_is_private_and_works_once(self):
        self.assertEqual(os.stat(self.ui.page_file).st_mode & 0o777, 0o600)
        key = self.file_key()
        self.enter()
        self.assertNotEqual(self.file_key(), key)  # a fresh one for the next browser
        response, _ = self.ask("GET", "/start?key=" + key)
        self.assertEqual((response.status, response.getheader("Set-Cookie")), (403, None))
        self.assertTrue(self.ui.host.startswith("127.") and self.ui.host != "127.0.0.1")  # no cookie shared with other local services

    def test_a_full_disk_leaves_the_key_in_the_file_valid(self):
        with patch.object(appui, "atomic_write", side_effect=OSError(28, "voll")), self.assertRaises(OSError):
            self.ui.enter(self.file_key())
        self.enter()

    def test_nothing_without_a_session(self):
        for path in ("/", "/api/view", "/api/history", "/api/diagnostics", "/static/app.js"):
            self.assertEqual(self.ask("GET", path)[0].status, 403, path)
        self.assertEqual(self.ask("POST", "/api/action", {"op": "learning.start"})[0].status, 403)
        self.assertEqual(self.calls, [])

    def test_page_calls_and_headers(self):
        cookie, csrf, page = self.enter()
        self.assertIn(f">{appui.version()[0]}<", page)
        self.assertNotRegex(page, r"\sstyle=|\son\w+=")  # the content policy blocks inline style and script
        response, body = self.ask("GET", "/api/history", Cookie=cookie)
        self.assertEqual(json.loads(body), [["user", "<b>Hi</b>", None]])  # data only; the script inserts it as text
        self.assertIn("default-src 'self'", response.getheader("Content-Security-Policy"))
        self.assertNotIn("innerHTML", appui.JS)
        response, body = self.ask("POST", "/api/message", {"text": "Hallo"}, Cookie=cookie, X_UGIN=csrf, Origin=self.ui.origin)
        self.assertEqual((response.status, json.loads(body)), (200, {"job": "j", "moved": False}))

    def test_a_second_tab_leaves_the_first_one_working(self):
        _, csrf, _ = self.enter()
        cookie, _, _ = self.enter()  # ./start.sh again: the browser keeps only the new cookie, the first tab its old page
        self.assertEqual(self.ask("POST", "/api/message", {"text": "Hallo"}, Cookie=cookie, X_UGIN=csrf)[0].status, 200)

    def test_foreign_pages_cannot_act(self):
        cookie, csrf, _ = self.enter()
        for headers in ({}, {"X_UGIN": "falsch"}, {"X_UGIN": csrf, "Origin": "http://boese.example"}, {"X_UGIN": csrf, "Origin": "null"}):
            response, _ = self.ask("POST", "/api/action", {"op": "learning.start"}, Cookie=cookie, **headers)
            self.assertEqual(response.status, 403, headers)
        self.assertNotIn("learning.start", self.calls)
        for host in ("boese.example", f"localhost:{self.ui.port}", f"127.0.0.1:{self.ui.port}", f"boese.example:{self.ui.port}"):  # DNS rebinding
            self.assertEqual(self.ask("GET", "/", Host=host, Cookie=cookie)[0].status, 421, host)

    def test_refusals_become_sentences(self):
        cookie, csrf, _ = self.enter()
        head = {"Cookie": cookie, "X_UGIN": csrf}
        response, body = self.ask("POST", "/api/message", {"text": ""}, **head)
        self.assertEqual(response.status, 400)
        self.assertIn("Zeichen", json.loads(body)["error"])
        self.assertEqual(self.ask("POST", "/api/message", [1], **head)[0].status, 400)
        # Its own status: the page puts a refused text back into the field, but never a "ja" that met another question.
        self.assertEqual(self.ask("POST", "/api/message", {"text": "ja", "answers": "alt"}, **head)[0].status, 409)
        self.assertEqual(self.ask("GET", "/api/nichts", Cookie=cookie)[0].status, 404)

    def test_quit_ends_the_server_and_removes_the_key(self):
        cookie, csrf, _ = self.enter()
        with patch.object(self.ui.server, "shutdown"):  # it takes up to half a second: a new start in between must not open this page
            self.ui.quit()
            self.assertFalse(self.ui.page_file.exists())
        self.assertEqual(self.ask("POST", "/api/quit", {}, Cookie=cookie, X_UGIN=csrf)[0].status, 200)
        self.thread.join(10)
        self.assertFalse(self.thread.is_alive())
        self.assertFalse(self.ui.page_file.exists())


class RunTests(unittest.TestCase):
    def test_one_ugin_per_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            page = Path(folder, "admin/oberflaeche.html")
            page.parent.mkdir()
            page.write_text("von einem Absturz")
            lock = appui.claim(page.parent)
            self.assertFalse(page.exists())  # its address is dead; a second starter must not open it
            self.assertEqual(os.stat(page.parent).st_mode & 0o777, 0o700)
            self.assertIsNone(appui.claim(page.parent))
            with patch.object(appui, "open_page", return_value=True) as opened, patch("builtins.print"):
                # Started twice at once: the first one opens its page itself, and the key in it works once.
                threading.Timer(0.5, page.write_text, ["neu"]).start()
                self.assertIs(appui.join(page.parent), True)
                opened.assert_not_called()
                self.assertIs(appui.join(page.parent), True)  # it runs already: its page opens again
                opened.assert_called_once()
                page.unlink()
                self.assertIs(appui.join(page.parent, seconds=0), False)
                # The first one is just ending: this start takes over instead of waiting for a page that never comes.
                threading.Timer(0.5, lock.close).start()
                lock = appui.join(page.parent)
            self.assertIsNone(appui.claim(page.parent))
            with patch("ugin.desktop.Desktop") as window:
                show(page.parent, "/x/brain.sock", "/x/usd.sock", window=True, lock=lock)
                window.assert_called_once()
                self.assertIs(appui.join(page.parent), False)  # an old window has no page: no waiting
                window.side_effect = TclError("no display name and no $DISPLAY environment variable")
                with self.assertRaisesRegex(SystemExit, "keinen Bildschirm"):  # over SSH: a sentence, no traceback
                    show(page.parent, "/x/brain.sock", "/x/usd.sock", window=True, lock=lock)
            lock.close()
            lock = appui.claim(page.parent)
            self.assertEqual((page.parent / "oberflaeche.lock").read_text(), "")
            lock.close()

    def test_a_left_over_socket_is_no_service(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "brain.sock")
            self.assertFalse(answers(path))
            with socket.socket(socket.AF_UNIX) as server:
                server.bind(str(path))
                server.listen(1)
                self.assertTrue(answers(path))
            self.assertTrue(path.exists())
            self.assertFalse(answers(path))

    def test_no_browser_means_window(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"DISPLAY": ":0"}):
            with patch.object(appui.webbrowser, "open", return_value=False) as browser:
                self.assertFalse(appui.run_local(folder, "/x/brain.sock", "/x/usd.sock"))
            self.assertTrue(browser.call_args[0][0].startswith("file:///"))
            self.assertFalse((Path(folder) / "oberflaeche.html").exists())
        with patch.dict(os.environ, {"DISPLAY": "", "WAYLAND_DISPLAY": ""}), patch.object(appui.webbrowser, "open") as browser:
            self.assertFalse(appui.open_page("/x"))
            browser.assert_not_called()

    @unittest.skipUnless(shutil.which("bwrap"), "bubblewrap unavailable")
    def test_the_process_that_reads_the_internet_sees_no_browser_profile(self):
        with tempfile.TemporaryDirectory() as folder:
            profile = Path(folder, ".mozilla/firefox/x")
            profile.mkdir(parents=True)
            (profile / "recovery.jsonlz4").write_text("cookie")
            with patch.dict(os.environ, {"HOME": folder, "UGIN_HOME": folder + "/UGINDATA"}):
                os.environ.pop("UGIN_JAIL", None)
                self.assertEqual(appui.browser_folders(), [Path(folder, ".mozilla")])
                Path(folder, ".config/google-chrome-beta").mkdir(parents=True)
                self.assertEqual(appui.browser_folders(), [Path(folder, ".mozilla"), Path(folder, ".config/google-chrome-beta")])
                command = jail.prefix("online", hidden=appui.browser_folders())
                # The portal and the stick gateway (web.sh) start this way: with that cookie they could use the page on this PC.
                portal = [sys.executable, "-m", "ugin.jail", "online", "--"]
                for start in (command, portal):
                    done = subprocess.run(start + [sys.executable, "-c", f"import os; print(os.listdir({folder + '/.mozilla'!r}))"],
                                          capture_output=True, text=True, timeout=60, cwd=jail.PROJECT)
                    self.assertEqual((done.stdout.strip(), done.returncode), ("[]", 0), done.stderr)
        # Both places that start this process pass the folders.
        for name in ("__main__", "acquirer"):
            self.assertIn("+ browser_folders())", Path(appui.__file__).with_name(name + ".py").read_text())


if __name__ == "__main__":
    unittest.main()
