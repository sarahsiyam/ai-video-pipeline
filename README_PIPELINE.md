Run the full pipeline: `./run_pipeline.sh 1.mp4 --text-source cohere`
Run Whisper-only: `./run_pipeline.sh 1.mp4 --text-source whisper`
Run in the foreground: `.venv/bin/python pipeline.py 1.mp4 --text-source cohere`
Check dependencies without loading a model: `.venv/bin/python pipeline.py 1.mp4 --check`
Rebuild merge and cut list only: `.venv/bin/python pipeline.py 1.mp4 --merge-only`
Whisper output: `transcript_1_whisper.json`
Cohere output: `transcript_1_cohere.json`
Merged output: `transcript_final.json`
Cut list: `cut_list.json`
