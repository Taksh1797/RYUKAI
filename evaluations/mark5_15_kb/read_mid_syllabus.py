"""Read mid-sem syllabus .doc file."""
import sys
sys.stdout.reconfigure(encoding='utf-8')
# Use python-docx or antiword
try:
    import docx
    doc = docx.Document('data/import/CT601-N/AI_midsyllabus.doc')
    for p in doc.paragraphs:
        print(p.text)
except Exception as e:
    print(f'docx failed: {e}')
    # Try antiword via subprocess
    import subprocess
    try:
        result = subprocess.run(['antiword', 'data/import/CT601-N/AI_midsyllabus.doc'], capture_output=True, text=True)
        print(result.stdout)
    except Exception as e2:
        print(f'antiword failed: {e2}')