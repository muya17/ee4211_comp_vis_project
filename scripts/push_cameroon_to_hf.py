import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HF_HOME = ROOT / '.hfcache'
os.environ['HF_HOME'] = str(HF_HOME)
os.environ['HF_HUB_CACHE'] = str(HF_HOME / 'hub')
HF_HOME.mkdir(parents=True, exist_ok=True)
tok = Path.home() / '.cache/huggingface/token'
if tok.exists() and not (HF_HOME / 'token').exists():
    (HF_HOME / 'token').write_bytes(tok.read_bytes())

from huggingface_hub import HfApi

REPO = 'muya-codes/cameroon-maize-field'
api = HfApi()
api.create_repo(REPO, repo_type='dataset', exist_ok=True)
api.upload_file(path_or_fileobj=str(ROOT / 'data/cameroon_field_eval.zip'),
                path_in_repo='cameroon_field_eval.zip', repo_id=REPO,
                repo_type='dataset', commit_message='add cameroon S/M1 field bundle')
api.upload_file(path_or_fileobj=str(ROOT / 'data/cameroon_hf_README.md'),
                path_in_repo='README.md', repo_id=REPO,
                repo_type='dataset', commit_message='add readme')
print('UPLOADED', REPO)
print('https://huggingface.co/datasets/' + REPO)
