# Visualisation app

The legacy Streamlit visualisation app lives in `apps/visualisation_app/`.
From the repository root, launch it with:

```bash
streamlit run apps/visualisation_app/vis_app.py
```

The app uses the legacy model, dataset, and preprocessing compatibility
packages. Install the project’s legacy/runtime dependencies before launching;
this command starts the UI and is not part of the core `aerial_seg_lab` API.
