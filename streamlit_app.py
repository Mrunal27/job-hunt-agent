"""Entry point for `uv run streamlit run streamlit_app.py`.

Streamlit puts the folder of the script it runs on Python's import path. Starting from the
repo root means `agent`, `tools`, `ui` and the rest import normally. (Streamlit Community
Cloud also looks for this file name by default, which helps when deploying later.)
"""

from ui.app import main

main()
