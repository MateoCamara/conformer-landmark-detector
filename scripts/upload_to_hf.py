"""
Upload an exported model directory to the HuggingFace Hub.

Usage:
    python scripts/upload_to_hf.py \
        --folder exports/conformer-landmark-detector \
        --repo mcamara/conformer-landmark-detector
"""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description='Upload model folder to HuggingFace Hub')
    parser.add_argument('--folder', type=str, required=True,
                        help='Exported model directory (from export_to_hf.py)')
    parser.add_argument('--repo', type=str, required=True,
                        help='Target repo id, e.g. mcamara/conformer-landmark-detector')
    parser.add_argument('--private', action='store_true',
                        help='Create the repo as private')
    parser.add_argument('--commit-message', type=str, default='Upload model')
    args = parser.parse_args()

    folder = Path(args.folder)
    required = ['model.safetensors', 'config.json', 'README.md']
    missing = [f for f in required if not (folder / f).exists()]
    if missing:
        raise FileNotFoundError(f"{folder} is missing: {missing}")

    from huggingface_hub import HfApi

    api = HfApi()
    user = api.whoami()['name']
    print(f"Logged in as: {user}")

    api.create_repo(args.repo, repo_type='model', exist_ok=True, private=args.private)
    print(f"Repo ready: https://huggingface.co/{args.repo}")

    api.upload_folder(
        folder_path=str(folder),
        repo_id=args.repo,
        repo_type='model',
        commit_message=args.commit_message
    )
    print(f"Uploaded {folder} -> https://huggingface.co/{args.repo}")


if __name__ == '__main__':
    main()
