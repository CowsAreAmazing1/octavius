"""
Internal functions for building datacubes, using existing methods from the `OctaviusAnalyser` class.
Handles access to all data avaliable in the catalogue, snapshot and config.
"""
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..data_management import OctaviusConfig
    from ..utils.loader import OctaviusCatalogue

# default libraries
from dataclasses import replace
from pathlib import Path

# other packages
import h5py
import numpy as np
from scipy.spatial.transform import Rotation

# internal imports
from ..data_management import (
    OctaviusConstants,
    SimulationData,
    build_reader,
)
from ..data_management.pipeline_management import load_internals
from ..data_management.snapshot_readers import SimbaReader
from ..utils.dynamic_analyser import (
    OctaviusAnalyser,
    _build_group_store,
    _build_particle_stores,
    _extract_results,
    _preload_stage_dependencies,
    align_orientations,
)
from .datacube import Axis
from .ifu_cube import IFUCube
from .density_cube import DensityCubeData
from .ifu_emulator import ifu_photometry, test_star_gas_pos
from ..log import get_logger

INTERNALS_FILEPATH = Path(__file__).parent.parent / "internals.yaml"

logger = get_logger()

class CubeAnalyser(OctaviusAnalyser):
    """Start of a class to handle building datacubes"""
    
    def splat_keys(
        self,
        group_type: str,
    ):
        assert self._reader.simulation_attributes is not None
        
        if group_type not in self._collections:
            raise KeyError(f"'{group_type}' is not present in the catalogue.")
        
        # All property data is in 'properties'; other keys store membership data, etc.
        group_data = self._collections[group_type]._data['properties']
        assert isinstance(group_data, h5py.Group)

        keys_1 = list(group_data.keys())
        print(f"Avaliable keys 1: {keys_1}")
        
        for key_1 in keys_1:
            data_1 = group_data[key_1]
            assert isinstance(data_1, h5py.Group) # Directory
            
            keys_2 = list(data_1.keys())
            print(f"Avaliable keys 2: {keys_2}")
            
            for key_2 in keys_2:
                data_2 = data_1[key_2]
                assert isinstance(data_2, h5py.Dataset) # File
                
                print(f"Size of {key_1}/{key_2}: {data_2.shape}")
                
    def splat_datasets(
        self
    ):
        """
        Prints a bunch of internal column? names used when reading snapshot data, specific to a gadget snapshot
        """
        print("===== READ RAW ========")
        print("\ndataset map:")
        for k, v in self._reader.dataset_map.items():
            print(f"    {k} : {v}")
        print("\ninverse ptype map:")
        for k, v in self._reader.inverse_ptype_map.items():
            print(f"    {k} : {v}")
        print("\nderived_columns:")
        for k, v, in self._reader.derived_columns.items():
            print(f"    {k} : {v}")
        print("\nparticle counts:")
        for k, v, in self._reader.particle_counts.items():
            print(f"    {k} : {v}")
            
        # ptype_map: dict[str, str] = NotImplemented  # for ptype names

        # dataset_map: dict[str, str] = NotImplemented  # for ptype datasets
        # dataset_map_overrides: dict[tuple[str, str], str] = (
        #     NotImplemented  # where common datasets have different ptype-specific names
        # )
        # column_indices: dict[str, int] = NotImplemented  # 2D arrays which need indexing
        # id_map: dict[str, str] = NotImplemented  # for halo IDs and particle IDs
        # particle_counts: dict[str, int] = NotImplemented
        # derived_columns: dict[str, Callable] = {}
    
    def read_simba_snapshot(
        self,
        group_type: str,
        group_indices: list[int] | np.ndarray | range,
        property_name: str,
        ptype: str,
    ) -> DensityCubeData:
        # i think this is simba-specific right now
        
        # Hack a smoothing length property into the underlying snapshot reader, for ptypes without a
        # proper "smoothing_length" ("SmoothingLength" ...) field. All ptypes (in a gadget snapshot)
        # have a somewhat equivalent AGS-Softening column
        if ptype != "gas":
            self._reader.dataset_map_overrides[(ptype, "smoothing_length")] = self.particle_smoothing_column(ptype)
        
        group_indices = np.sort(np.asarray(group_indices, dtype=np.int64))
        
        # Center of the cube in physical coordinates
        group_data = self._collections[group_type]._data["properties"]
        assert isinstance(group_data, h5py.Group)
        com_pos_baryon = group_data["core/com_pos_baryon"]
        assert isinstance(com_pos_baryon, h5py.Dataset)
        coms = com_pos_baryon[group_indices]
        mean_com = np.mean(coms, axis=0)
        
        spatial_columns = {ptype: [
            "pos",
            "smoothing_length",
            property_name
        ]}
        spatial_subset_data = self._extract_groups(
            group_type=group_type,
            group_indices=group_indices,
            ptype_columns=spatial_columns,
        )
        
        particles = _build_particle_stores(subset_data=spatial_subset_data, internals=self._internals)
        spatial_data = particles[ptype]
        
        group_collection = self._catalogue.haloes if group_type == "galoes" else self._catalogue.galaxies
        assert group_collection is not None
        
        
        return DensityCubeData(
            pos=spatial_data["pos"],
            property=spatial_data[property_name],
            smoothing_length=spatial_data["smoothing_length"],
            com=mean_com,
            angular_momentum=None,
            config=self._config,
        )
        
    def particle_smoothing_column(self, ptype: str) -> str:
        if isinstance(self._reader, SimbaReader):
            if ptype == "gas": # The smoothing_length column already exists
                raise ValueError("This should really be checked first")
            return "AGS-Softening"
        raise NotImplementedError("Havent looked at snapshots from other simulations yet")
        
    def get_num_particles(self, ptype: str, group_index: int):
        assert self._catalogue.galaxies is not None, "Catalogue is not set."
        return len(self._catalogue.galaxies.get_particle_indices(ptype, group_index))
    
    
    
    # IFU stuff
    def run_ifu(
        self,
        group_index: int,
        orientation: str | np.ndarray | Rotation = "face-on",
        grid_shape: tuple[int, int] | list[int] | None = None,
    ) -> IFUCube:
        """
        Runs the IFU emulation photometry pipeline for one galaxy, with optional rotation, and output-grid shape.

        Parameters
        ----------
        group_index: int
            The index into the Octavius catalogue of the galaxy to run on.
        orientation: str | np.ndarray | Rotation | None
            Orientation to rotate the galaxies into. ``edge-on`` and ``side-on`` are available, or a bespoke (3, 3) rotation
            matrix can be passed. If left blank, the default positions will be used.
        grid_shape: tuple[int, int] | None
            Number of output pixels along the two spatial axes. When omitted, the pipeline chooses a resolution based on gas
            smoothing lengths. The output field spans all stellar positions.

        Returns
        -------
        result: IFUCube
            Computed spectra, output columns, and spatial and wavelength axes.
        """
        if grid_shape is not None:
            if (
                not isinstance(grid_shape, (tuple, list))
                or len(grid_shape) != 2
                or any(
                    isinstance(size, (bool, np.bool_))
                    or not isinstance(size, (int, np.integer))
                    or size <= 0
                    for size in grid_shape
                )
            ):
                raise ValueError("grid_shape must contain two positive integers (n_x, n_y).")
            grid_shape = (int(grid_shape[0]), int(grid_shape[1]))
        else:
            # Zero requests the existing smoothing-length-derived default.
            grid_shape = (0, 0)

        group_type = "galaxies"  # only runs on galaxies
        if group_type not in self._collections:
            raise KeyError(f"'{group_type}' is not present in the catalogue.")

        ifu = self._internals.stages["photometry"]
        self._verify_dependencies(stage=ifu, group_type=group_type)

        single_index = np.array([group_index])
        
        # get columns needed by photometry
        ptype_columns = self._resolve_stage_columns(stage=ifu, group_type=group_type)
        gal_reqs = {"star": ptype_columns["star"], "gas": ptype_columns["gas"]}
        gal_data = self._extract_groups(group_type=group_type, group_indices=single_index, ptype_columns=gal_reqs)

        particles = _build_particle_stores(subset_data=gal_data, internals=self._internals)
        galaxies = _build_group_store(
            group_type="galaxies", group_indices=single_index, subset_data=gal_data, internals=self._internals
        )

        # dependencies
        _preload_stage_dependencies(
            collection=self._collections["galaxies"],
            group_store=galaxies,
            group_indices=single_index,
            stage=ifu,
            internals=self._internals,
        )

        groups = {"galaxies": galaxies}

        align_orientations(galaxies=galaxies, orientation=orientation)  # modifies in place
        if isinstance(orientation, str):
            los_axis = "Z" if orientation == "face-on" else "X"
            config = replace(self._config, viewing_axis=los_axis)
            logger.debug(
                f"Overriding viewing_axis parameter to '{los_axis}' for requested orientation {orientation}."
            )
        else:
            config = self._config
            

        assert self._reader.simulation_attributes is not None
        sim_data = SimulationData(
            simulation=self._reader.simulation_attributes,
            constants=self._constants,
            particles=particles,
            groups=groups,
        )

        pre_columns = set(galaxies.columns.keys())
        x_coordinates, y_coordinates = ifu_photometry(
            simulation_data=sim_data,
            config=config,
            group_index=group_index,
            grid_shape=grid_shape,
        )
        results = _extract_results(
            group_store=galaxies, group_type=group_type, group_indices=single_index, pre_columns=pre_columns
        )

        with h5py.File(config.photometry_table_path, "r") as f:
            wavelengths = f["ssp"]["wavelengths"][:]

        results.columns["wavelengths"] = wavelengths

        return IFUCube(
            group_type=results.group_type,
            group_indices=np.array([group_index]),
            columns=results.columns,
            axes=(
                Axis(name="x", unit="kpc", coordinates=x_coordinates),
                Axis(name="y", unit="kpc", coordinates=y_coordinates),
                Axis(name="wavelength", unit="Angstrom", coordinates=wavelengths),
            ),
        )
        
    
    # debug for looking at how grid positions and gas/star positions compare
    def star_gas_pos(
        self,
        group_indices: list[int] | np.ndarray,
        orientation: str | np.ndarray | Rotation = "face-on",
    ) -> tuple[np.ndarray, np.ndarray, int, int, float, float, float]:
        group_indices = np.sort(np.asarray(group_indices, dtype=np.int64))  # sort to avoid h5py problems

        group_type = "galaxies"  # only runs on galaxies
        if group_type not in self._collections:
            raise KeyError(f"'{group_type}' is not present in the catalogue.")

        group_indices = np.sort(np.array(group_indices))
        ifu = self._internals.stages["photometry"]
        self._verify_dependencies(stage=ifu, group_type=group_type)

        # get columns needed by photometry
        ptype_columns = self._resolve_stage_columns(stage=ifu, group_type=group_type)
        gal_reqs = {"star": ptype_columns["star"], "gas": ptype_columns["gas"]}
        gal_data = self._extract_groups(group_type=group_type, group_indices=group_indices, ptype_columns=gal_reqs)

        particles = _build_particle_stores(subset_data=gal_data, internals=self._internals)
        galaxies = _build_group_store(
            group_type="galaxies", group_indices=group_indices, subset_data=gal_data, internals=self._internals
        )

        # dependencies
        _preload_stage_dependencies(
            collection=self._collections["galaxies"],
            group_store=galaxies,
            group_indices=group_indices,
            stage=ifu,
            internals=self._internals,
        )

        groups = {"galaxies": galaxies}

        align_orientations(galaxies=galaxies, orientation=orientation)  # modifies in place
        if isinstance(orientation, str):
            los_axis = "Z" if orientation == "face-on" else "X"
            config = replace(self._config, viewing_axis=los_axis)
            logger.debug(
                f"Overriding viewing_axis parameter to '{los_axis}' for requested orientation {orientation}."
            )
        else:
            config = self._config

        assert self._reader.simulation_attributes is not None
        sim_data = SimulationData(
            simulation=self._reader.simulation_attributes,
            constants=self._constants,
            particles=particles,
            groups=groups,
        )

        return test_star_gas_pos(simulation_data=sim_data, config=config)


def build_cube_analyser(
    catalogue: OctaviusCatalogue,
    config: OctaviusConfig,
    snapshot_path: Path | None = None,
) -> CubeAnalyser:
    """
    Constructs a CubeAnalyser object, from which one can build datacubes.
    
    `get_useful_density_cube_data`

    Parameters
    ----------
    catalogue: OctaviusCatalogue
        OctaviusCatalogue object corresponding to the snapshot.
    config: OctaviusConfig
        OctaviusConfig object.
    snapshot_path: pathlib.Path or None
        Path object pointing to the original, raw snapshot (overrides config field).

    Returns
    -------
    analyser: OctaviusAnalyser
        An OctaviusAnalyser object.

    Notes
    -----
    The config can be modified from the one used to create the snapshot. Pipeline-specific parameters will be disregarded.
    """
    # initialise data structures
    constants = OctaviusConstants(mu=config.MU, frad=config.FRAD)
    snapshot_path = snapshot_path or config.snapshot_path
    reader = build_reader(snapshot_path=snapshot_path, constants=constants, config=config)
    internals = load_internals(internals_filepath=INTERNALS_FILEPATH, config=config)

    return CubeAnalyser(
        reader=reader,
        catalogue=catalogue,
        config=config,
        constants=constants,
        internals=internals,
    )
