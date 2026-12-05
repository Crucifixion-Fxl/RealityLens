#!/bin/bash
# Refresh the live page (GitHub Pages, docs/index.html) and push.
#   bash scripts/update_site.sh ["commit message"]
# The page is ONLY the news (owner, 1 Dec): edit scripts/site_news.json (newest items, with tags + img / video paths under
# docs/) and scripts/site_now.json (the "Currently trying" card), put new pictures in docs/figs and videos in docs/videos.
set -e
cd "$(dirname "$0")/.."
python3 scripts/build_site.py
git add docs/index.html docs/figs docs/videos docs/site scripts/site_news.json scripts/site_now.json scripts/build_site.py scripts/update_site.sh
git diff --cached --quiet || git commit -q -m "${1:-Live page update}

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push -q && echo SITE_PUSHED
