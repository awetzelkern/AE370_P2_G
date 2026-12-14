# AE 370 · Sound transmission through a graded foam wall

Start with [main-temp.ipynb](main-temp.ipynb). It models a 100 Hz engine tone passing through aluminum, graded foam and Nomex into a cabin.

## Run the study

1. From this directory, install the dependencies with `python3 -m pip install -r requirements.txt` in your Python environment.
2. Open the notebook in VS Code with the Jupyter extension or in JupyterLab. Select that Python environment and run all cells.
3. The final cell writes `graded_wall.gif`. Skip it for a faster run. Set `RUN_RADAU = True` in section 7 to also compute the slower, alternative pressure snapshots.

## Change the model

[acoustics.py](acoustics.py) holds the source, material parameters and numerical methods. Restart the kernel after editing it.

- Edit `properties()` to change the foam profile. Depth runs from zero at the aluminum to one at the Nomex. The profile is illustrative. The material constants are specific to the 100 Hz study.
- Edit `wall_with_foam()` to change the geometry. Keep the wall between the probes at 0.5 m and 1.5 m. Section 6 sweeps thickness from 1 to 10 cm.
- Use `N_BASE` in the module and `DT_TEST` in the notebook to adjust the grid and time step. Section 4 checks sensitivity to both.

The transient solvers integrate material coefficients over each grid cell. The separate harmonic solver integrates through the continuous profile to check transmission loss. Both calculations are numerical. The default 49 mm foam gives about 11.03 dB with BDF2 and 11.02 dB with the harmonic solver.

The original [main.ipynb](main.ipynb) and [wall_wave_animation.gif](wall_wave_animation.gif) remain available for the uniform foam case.
