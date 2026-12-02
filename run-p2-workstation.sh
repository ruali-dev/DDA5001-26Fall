#!/usr/bin/env bash
set -euo pipefail
umask 077

repo_id=ruali-dev/DDA5001-p1-checkpoints
archive=part2-analysis.zip

die() {
    printf '%s\n' "$*" >&2
    exit 1
}

case "${1:-}" in
    --help|-h)
        printf '%s\n' 'Usage: bash run-p2-workstation.sh [--upload-only]' \
            "Train, evaluate, export and upload to the private Hugging Face repository $repo_id." \
            'Set P2_WORKSTATION_DIR to override ~/work/project2.' \
            'Use --upload-only to export or upload an existing run.'
        exit 0
        ;;
    ""|--upload-only) (( $# <= 1 )) || die 'Use --help for usage.' ;;
    *) die 'Use --help for usage.' ;;
esac

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
cd -- "$root/p2"
shared=$(realpath -e -- "${P2_WORKSTATION_DIR:-$HOME/work/project2}") ||
    die 'The classroom project folder is missing. Set P2_WORKSTATION_DIR if it is in a different location.'
python_bin=${P2_SFT_PYTHON:-"$shared/.project2/env/sft/bin/python"}
[[ -x "$python_bin" ]] || die "Missing SFT Python environment: $python_bin"

if [[ ${1:-} != --upload-only ]]; then
    [[ ! -e booking-run && ! -e "$archive" ]] ||
        die 'A run or ZIP already exists. Use --upload-only for a completed run.'
    [[ -d "$shared/.project2" && -d "$shared/assets" ]] ||
        die "Missing classroom model, environment or evaluation assets in $shared"
fi

read -rsp "Hugging Face token for $repo_id: " hf_token || die 'Token input ended.'
printf '\n'
[[ -n "$hf_token" ]] || die 'Enter a token with write access to the private repository.'

hf_results() {
    HF_TOKEN="$hf_token" HF_HUB_OFFLINE=0 "$python_bin" - "$repo_id" "$archive" "$1" <<'PY'
import sys

from huggingface_hub import HfApi

repo_id, archive, action = sys.argv[1:]
api = HfApi(endpoint="https://huggingface.co")
if not api.repo_info(repo_id, repo_type="model").private:
    raise SystemExit(f"Repository {repo_id} must be private.")
if action == "upload":
    path_in_repo = f"p2/{archive}"
    api.upload_file(
        path_or_fileobj=archive, path_in_repo=path_in_repo, repo_id=repo_id, repo_type="model"
    )
    print(f"Uploaded https://huggingface.co/{repo_id}/resolve/main/{path_in_repo}")
PY
}

linked_project=
linked_assets=
export_dir=
cleanup() {
    if [[ -n "$linked_project" && -L .project2 && $(readlink -- .project2) == "$linked_project" ]]; then
        rm -- .project2
    fi
    if [[ -n "$linked_assets" && -L assets && $(readlink -- assets) == "$linked_assets" ]]; then
        rm -- assets
    fi
    if [[ -n "$export_dir" ]]; then
        rm -f -- "$export_dir/$archive"
        rmdir -- "$export_dir"
    fi
}
trap cleanup EXIT

if [[ ${1:-} != --upload-only ]]; then
    hf_results preflight || die 'Check that the repository is private and this token can access it.'

    if [[ -e .project2 || -L .project2 ]]; then
        [[ -L .project2 && $(realpath -e -- .project2) == "$(realpath -e -- "$shared/.project2")" ]] ||
            die 'The existing p2/.project2 points elsewhere.'
    else
        ln -sT -- "$shared/.project2" .project2
        linked_project=$shared/.project2
    fi
    if [[ -e assets || -L assets ]]; then
        [[ $(realpath -e -- assets) == "$(realpath -e -- "$shared/assets")" ]] ||
            die 'The existing p2/assets points elsewhere.'
    else
        ln -sT -- "$shared/assets" assets
        linked_assets=$shared/assets
    fi
    bash run.sh
fi

if [[ ! -f "$archive" ]]; then
    export_dir=$(mktemp -d .part2-export.XXXXXXXX)
    python3 export_analysis.py --output "$export_dir/$archive"
    mv -nT -- "$export_dir/$archive" "$archive"
fi
printf 'Local archive: %s/p2/%s\n' "$root" "$archive"
hf_results upload || die 'Upload failed. Retry with --upload-only using the archive above.'
