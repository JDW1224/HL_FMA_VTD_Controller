"""Rotate scoring records between runs, after all monitoring writers stop."""
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    active = Path('/tmp/hlvtd_agents')
    history = Path('/tmp/hlvtd_score_history')
    session_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    active.mkdir(exist_ok=True)
    if any(active.iterdir()):
        history.mkdir(exist_ok=True)
        archive = history / session_id
        archive.mkdir()
        # Preserve the old score as readable text as well as raw evidence.
        result = subprocess.run(
            [sys.executable, str(Path(__file__).with_name('score.py'))],
            capture_output=True, text=True, check=True)
        (archive / 'score_summary.txt').write_text(result.stdout, encoding='utf-8')
        for entry in list(active.iterdir()):
            shutil.move(str(entry), str(archive / entry.name))
        print('Previous scoring run archived:', archive)
    (active / 'session.json').write_text(json.dumps({
        'sessionId': session_id,
        'startedAt': datetime.now(timezone.utc).isoformat(),
        'route': sys.argv[1] if len(sys.argv) > 1 else '',
        'host': sys.argv[2] if len(sys.argv) > 2 else '',
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    (active / 'route.txt').write_text(sys.argv[1] if len(sys.argv)>1 else '', encoding='utf-8')
    print('Fresh scoring run:', session_id)


if __name__ == '__main__':
    main()
