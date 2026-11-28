# F1 State Space Model Extension 1

## How to Run 
First install python uv. 

Run this to sync up the virtual environment(`uv run` will automatically do it if skipped):
```
uv sync
```


To run the models you have to install cmdstan(increase number of cores to speed up installation):
```
# Linux
uv run python -c "import cmdstanpy; raise SystemExit(not cmdstanpy.install_cmdstan(version='2.39.0', cores=2))"
# Windows
uv run python -c "import cmdstanpy; raise SystemExit(not cmdstanpy.install_cmdstan(version='2.39.0', cores=2, compiler=True))"
```

Run the model:
```
uv run fit_models.py
```
Output is saved to `./results/`


To collect the data if required(f1 account required):
```
uv run collect_data.py
```

Then to pre-process it:
```
uv run preprocess_data.py
```
The data is saved to `./data/`

### Run without uv:
Install these dependencies in your virtual environment:
```
cmdstanpy==1.3.2
fastf1==3.9.2
matplotlib>=3.11.2
pandas>=2.3.3
```

Then run all the above commands with `python` prefix instead of `uv run`
