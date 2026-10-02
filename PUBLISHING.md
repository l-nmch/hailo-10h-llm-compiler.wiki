# Publishing this wiki

A GitHub wiki is a **separate git repository** from your main repo. These
files are prepared here so publishing is a copy-paste-push operation.

## One-time: enable the wiki

On the GitHub repository: *Settings → Features → Wikis → Check*.

## Publish / update

```bash
git clone git@github.com:<owner>/<repo>.wiki.git wiki-repo
cp wiki/*.md wiki-repo/
cd wiki-repo
git add .
git commit -m "Sync wiki content"
git push origin master        # branch may be 'main' on newer wikis — check
```

GitHub auto-detects `_Sidebar.md` (navigation) and `Home.md` (landing
page). Internal `[[Page-Name]]` links resolve automatically once pages
exist under those names.

## Conventions used in these files

| Convention | Why |
|---|---|
| `[[Page]]` links | Gollum wikilinks; render as links inside GitHub |
| relative `../tree/main/...` URLs | deep-links into the main repository's code/docs |
| `_Sidebar.md` | global navigation on every page |
| Title-case-hyphenated filenames | readable bare `[[...]]` links without aliases |

## Content rules (mirroring CONTRIBUTING.md)

- No proprietary material (no DFC wheels, official HEFs/recipes/graphs,
  firmware, long proprietary-source excerpts). The one exception, as in
  CONTRIBUTING.md: the publicly downloadable Hailo recipe kept in the main
  repo's `recipes/`.
- No dates or timelines anywhere.
- Claims need evidence; negative results welcome.
- When you learn something new, update BOTH the relevant wiki page AND the
  corresponding `docs/` file in the main repo — the repo stays canonical,
  the wiki stays explanatory.
