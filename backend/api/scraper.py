import subprocess
import os
import sys

SCRAPER_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 
    "scripts", 
    "scraper.py"
)

def run_scraper():
    """
    Rulează scraper.py și returnează (success, message).
    """
    try:
        result = subprocess.run(
            [sys.executable, SCRAPER_PATH],
            capture_output=True,
            text=True,
            timeout=120
        )
        if result.returncode == 0:
            return True, "Scraper executat cu succes\n" + result.stdout
        else:
            return False, f"Scraper a eșuat: {result.stderr}"
    except subprocess.TimeoutExpired:
        return False, "Scraper timeout (>120s)"
    except Exception as e:
        return False, f"Eroare la rularea scraper: {str(e)}"
