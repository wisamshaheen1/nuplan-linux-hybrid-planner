from pathlib import Path
import os
from hydra import initialize, compose
from hydra.core.global_hydra import GlobalHydra
from nuplan.planning.script.run_nuboard import main as main_nuboard

base_path = Path.home() / "nuplan"

os.environ.update({
    'NUPLAN_DATA_ROOT': str(base_path / "dataset"),
    'NUPLAN_EXP_ROOT': str(base_path / "exp"),
    'NUPLAN_DB_FILES': str(base_path / "dataset<REDACTED>
    'NUPLAN_MAPS_ROOT': str(base_path / "dataset<REDACTED>
    'NUPLAN_MAP_VERSION': "nuplan-maps-v1.0",
})

simulation_path = str("<REDACTED>")

nuboard_file = "nuboard_1750851909.nuboard"

# Reset Hydra (important for re-running scripts)
GlobalHydra.instance().clear()

# Load and launch nuBoard config
with initialize(config_path="nuplan<REDACTED>
    cfg = compose(config_name="default_nuboard", overrides=[
        "scenario_builder=nuplan_mini",
        f"simulation_path={simulation_path}",
        f"+nuboard_file_name={nuboard_file}",
    ])

main_nuboard(cfg)
