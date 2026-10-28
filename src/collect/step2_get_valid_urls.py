import os
import json
from tqdm import tqdm
import fire

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_DATA_DIR = os.path.join(PROJECT_ROOT, "data")
DEFAULT_PYPI_LIST = os.path.join(DEFAULT_DATA_DIR, "pypi_rankings.jsonl")
DEFAULT_OUT_PATH = os.path.join(DEFAULT_DATA_DIR, "valid_top_pypi_gitrepos.jsonl")

def load_jsonl(file_path):
    with open(file_path, 'r') as f:
        return [json.loads(line) for line in f if line.strip()]

def save_json(data, file_path):
    os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
    with open(file_path, 'w') as f:
        json.dump(data, f, indent=2)

def main(pypi_list_path=DEFAULT_PYPI_LIST, repo_info_path=None, out_path=DEFAULT_OUT_PATH, save_file_name=None):
    # Support both argument names (pypi_list_path / repo_info_path, out_path / save_file_name)
    input_path = repo_info_path or pypi_list_path
    output_path = save_file_name or out_path

    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found at {input_path}")

    data = load_jsonl(input_path)
    valid_repo = []
    for item in data:
        if item.get('github'):
            valid_repo.append(item['github'])

    # extract git repo from urls
    repo_names = []
    for url in tqdm(valid_repo, desc="Parsing GitHub URLs"):
        if "https://github.com/" not in url:
            continue
        else:
            try:
                url_clean = url[url.index("https://github.com") + len("https://github.com"):]
                splitted = [x.strip() for x in url_clean.split('/') if x.strip() != ""]
                repo_name = f"{splitted[0].strip()}/{splitted[1].strip()}"
                repo_names.append(repo_name)
            except Exception as e:
                print(f"Error while parsing git-repo name from {url}: skipping {url}")
    repo_names = sorted(list(set(repo_names)))
    print(f"Total number of valid repos: {len(repo_names)}")

    save_json(repo_names, output_path)
    print(f"Saved valid repos to {output_path}")

if __name__ == '__main__':
    fire.Fire(main)
