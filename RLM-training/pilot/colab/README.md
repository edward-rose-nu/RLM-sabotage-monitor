# Run the pilot on Colab

1. Open `train_pilot.ipynb` in Colab (File → Upload notebook, or open it from Google Drive).
2. Runtime → Change runtime type → **A100** or **H100**.
3. Upload `rlm-pilot-colab.tar.gz` with the Files pane, or keep this whole folder in Google Drive.
4. Runtime → **Run all**, then click **Allow** when asked for Google Drive.
5. Leave the tab open (~2–3 h). The results zip downloads and is saved in Drive.

No archive here (fresh clone)? From the repo root: `python3 RLM-training/pilot/scripts/package_colab.py --pilot <path/to/pilot-ds-flash-v3>`
