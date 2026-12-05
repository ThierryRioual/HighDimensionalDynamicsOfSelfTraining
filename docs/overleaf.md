# Overleaf workflow

The research checkout keeps the local manuscripts under `manuscripts/`. Clone each Overleaf project in a separate directory under the workspace's sibling `overleaf/` folder. This keeps each Overleaf Git history separate and lets the research checkout retain the code, manuscript sources, and generated paper figures in one place.

| Local manuscript | LaTeX root |
| --- | --- |
| `binary_self_training` | `manuscripts/binary_self_training/main.tex` |
| `class_covariance` | `manuscripts/class_covariance/main.tex` |
| `discontinuous_first_order` | `manuscripts/discontinuous_first_order/main.tex` |

## Connect an existing project

From the research checkout, create the clone using the Git URL shown in the Overleaf project's **Integrations → Git** panel. Availability depends on the project's access to the premium Git integration. On macOS, this command uses Keychain for the token and configures it only for the new clone.

```sh
mkdir -p ../overleaf
git clone -c credential.helper=osxkeychain \
  'https://git@git.overleaf.com/PROJECT_ID' ../overleaf/PROJECT_ID
```

If Git prompts for a password, enter the Overleaf Git token in the terminal prompt. Generate it in Overleaf Account Settings. Keep it out of URLs, shell commands, chat messages, and repository files. [Overleaf token instructions](https://docs.overleaf.com/integrations-and-add-ons/git-integration-and-github-synchronization/git-integration/git-integration-authentication-tokens)

## Review and sync

1. In the Overleaf clone, check `git status --short` and run `git pull --ff-only` when the tree is clean. If the pull cannot fast-forward, inspect the local and remote commits before reconciling them.
2. From the research checkout, compare the current sources and assets in both directions. Substitute the appropriate manuscript and clone names.

   ```sh
   python3 scripts/overleaf.py compare binary_self_training ../overleaf/PROJECT_ID
   ```

   The diff reads from Overleaf to local. Exit status 1 indicates differences. Review the diff and bring collaborators' changes into the local manuscript before preparing an update. Apply approved changes to the clone by file or hunk, preserving Overleaf-only material. The helper compares LaTeX sources, bibliography, styles, and common figure formats. Review other project files separately with `git status` and `git diff` in the clone.
3. Build the local revision, then build the exact publication candidate from the clone with its selected main document.

   ```sh
   python3 scripts/overleaf.py build binary_self_training
   ```

4. Review the clone's diff, stage the intended files, and commit when approved. Pull or fetch again before publishing. Push only with explicit approval. Check the clone’s upstream with `git branch -vv` and use that branch for synchronization. Overleaf documents that Git pushes can affect comments and tracked changes and that renames can remove their metadata. Try the first push on a disposable project, especially if collaborators use those features. [Overleaf Git behavior](https://docs.overleaf.com/integrations-and-add-ons/git-integration-and-github-synchronization/git-integration/advanced-git-operations)

## ZIP fallback

Generate a source archive with `main.tex` at the ZIP root. Use a new filename for each export.

```sh
python3 scripts/overleaf.py export binary_self_training \
  outputs/overleaf_exports/binary_self_training.zip
```
