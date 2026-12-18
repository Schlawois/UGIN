"""Echter Tk-/Xvfb-Test. Nur im Test-Backend simulierter 45-°C-Sensor.

python3 tests/gui_smoke.py --xvfb /pfad/zu/Xvfb --screenshot docs/desktop-v02.png
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))
from ugin.common import rpc
from ugin.security import build_manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--xvfb', default=shutil.which('Xvfb'))
    parser.add_argument('--screenshot', required=True)
    args = parser.parse_args()
    if not args.xvfb:
        raise SystemExit('NICHT GEPRÜFT: Xvfb nicht verfügbar.')
    display = ':181'
    report = {'display': 'Echter Xvfb/Tk-Render', 'sensor': 'Nur Test-Backend: simuliert 45 °C',
              'os_accounts': 'Entwicklungsmodus, gleiche UID; keine Produktions-OS-Abnahme'}
    children = []
    with tempfile.TemporaryDirectory(prefix='ugin-gui-') as temp:
        root = Path(temp)
        conf = root / 'config'; conf.mkdir()
        for name in ('core.json', 'policy.json'):
            (conf / name).write_bytes((PROJECT / 'config' / name).read_bytes())
        build_manifest(conf, [conf / 'core.json', conf / 'policy.json'])
        env = dict(os.environ, DISPLAY=display, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', PYTHONPATH=str(PROJECT),
                   LIBGL_ALWAYS_SOFTWARE='1', __GLX_VENDOR_LIBRARY_NAME='mesa',
                   __EGL_VENDOR_LIBRARY_FILENAMES='/usr/share/glvnd/egl_vendor.d/50_mesa.json')
        try:
            children.append(subprocess.Popen([str(Path(args.xvfb).resolve()), display, '-screen', '0', '1280x820x24', '-nolisten', 'tcp', '-ac', '-extension', 'GLX'], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE))
            for _ in range(50):
                if Path('/tmp/.X11-unix/X181').exists():
                    break
                if children[0].poll() is not None:
                    raise RuntimeError('Xvfb startet nicht: ' + children[0].stderr.read().decode()[:1000])
                time.sleep(.1)
            for name in ('suu', 'usd'):
                command = [sys.executable, '-m', 'ugin', name, '--state', str(root), '--config', str(conf)]
                children.append(subprocess.Popen(command, env=env, cwd=PROJECT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE))
                for _ in range(60):
                    if (root / (name + '.sock')).exists():
                        break
                    time.sleep(.05)
            # Testquelle außerhalb von Produktivcode; kein "Temperaturschutz aus"-Schalter.
            backend = '''
import signal,threading,sys
from ugin.app import App
from ugin.common import serve
a=App(sys.argv[1],sys.argv[2],config=sys.argv[3])
a.learner.sensor=lambda:45
stop=threading.Event();a.stop_event=stop
signal.signal(signal.SIGTERM,lambda *_: (a.learner.stop(),stop.set()))
try:serve(sys.argv[4],a.handle,stop)
finally:a.close()
'''
            children.append(subprocess.Popen([sys.executable, '-c', backend, str(root), str(root/'usd.sock'), str(conf), str(root/'brain.sock')], env=env, cwd=PROJECT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE))
            for _ in range(80):
                if (root/'brain.sock').exists():break
                time.sleep(.05)
            os.environ['DISPLAY'] = display
            from ugin.desktop import Desktop
            desktop = Desktop(root/'brain.sock', root/'usd.sock')
            ticks = [0]
            def tick():
                ticks[0] += 1
                desktop.root.after(40, tick)
            desktop.root.after(40,tick)
            desktop.entry.insert('1.0','15 × 27 erklären')
            desktop.send()
            desktop.root.after(1000,lambda:desktop.call('learning.start'))
            def finish():
                from PIL import ImageGrab
                text = desktop.chat.get('1.0','end')
                report['chat_answer_405'] = '405' in text
                desktop.copy_last()
                report['clipboard_answer_405'] = '405' in desktop.root.clipboard_get()
                report['gui_ticks_during_8_seconds'] = ticks[0]
                status = rpc(root/'brain.sock','status')
                report['learning'] = status['learning']
                report['independent_safety'] = desktop.safety
                screenshot = Path(args.screenshot)
                screenshot.parent.mkdir(parents=True,exist_ok=True)
                ImageGrab.grab(xdisplay=display).save(screenshot)
                rpc(root/'brain.sock','learning.stop')
                desktop.close()
            desktop.root.after(8500,finish)
            desktop.run()
            assert report.get('chat_answer_405'), 'GUI-Chat lieferte kein korrektes Werkzeugergebnis'
            assert report.get('clipboard_answer_405'), 'Antwort-Kopierfunktion fehlgeschlagen'
            assert report.get('gui_ticks_during_8_seconds',0) >= 80, 'GUI-Hauptthread reagierte während Training nicht ausreichend'
            assert report['independent_safety']['usd'], 'Unabhängiger USD-Status nicht gelesen'
            report['passed'] = True
        finally:
            for child in reversed(children):
                if child.poll() is None:child.terminate()
                try:child.communicate(timeout=15)
                except subprocess.TimeoutExpired:child.kill();child.communicate()
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
