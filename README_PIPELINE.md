Run the full pipeline: `./run_pipeline.sh 1.mp4 --text-source cohere`
Run Whisper-only: `./run_pipeline.sh 1.mp4 --text-source whisper`
Run in the foreground: `.venv/bin/python pipeline.py 1.mp4 --text-source cohere`
Check dependencies without loading a model: `.venv/bin/python pipeline.py 1.mp4 --check`
Rebuild merge and cut list only: `.venv/bin/python pipeline.py 1.mp4 --merge-only`
Whisper output: `transcript_1_whisper.json`
Cohere output: `transcript_1_cohere.json`
Merged output: `transcript_final.json`
Cut list: `cut_list.json`
Enrichment/review input: `enrichment.json`

Review captions before export (only approved captions are exported):
`.venv/bin/python review.py --enrichment enrichment.json --list`
`.venv/bin/python review.py --enrichment enrichment.json --approve seg_001`
`.venv/bin/python review.py --enrichment enrichment.json --reject seg_002`
`--approve-all` is available for testing only.
After reviewing, rerun the same normal pipeline command; unchanged visual-plan
and enrichment stages are reused so the chosen statuses are preserved. Avoid
`--merge-only` after review because it deliberately rebuilds earlier stages.

Stage 7 cuts `action: "cut"` intervals and writes `exported.mp4` plus an ASS
sidecar. Use `--burn-in` to render approved captions into the video, or
`--no-captions` to explicitly export without captions when none are approved.
For example: `.venv/bin/python pipeline.py 1.mp4 --burn-in`
