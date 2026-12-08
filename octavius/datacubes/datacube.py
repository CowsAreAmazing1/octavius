"""
Functions for generic completed datacubes. Currently handles visualisation.
"""

# nothing specifically needed for type checking (yet)

# default libraries
from typing import Literal
from pathlib import Path
from dataclasses import dataclass

# other packages
import numpy as np

# datacube packages (NOTE: does doing this here make them required by default?)
from itertools import cycle

from ..log import get_logger, configure_logger  

INTERNALS_FILEPATH = Path(__file__).parent.parent / "internals.yaml"

logger = get_logger()


@dataclass
class Axis:
    """One axis of a datacube. Allows clean specification of the axis and its properties."""
    
    name: str
    unit: str
    coordinates: np.ndarray


@dataclass
class DataCube:
    """A generic datacube with 3 axes"""
    
    data: np.ndarray
    axes: tuple[Axis, Axis, Axis]
    quantity: str
    unit: str    
    
    def __post_init__(self):
        if self.data.ndim != 3:
            raise ValueError(f"Data must be a 3D array. Got shape: {self.data.shape}")
        
        for dimension, axis in enumerate(self.axes):
            if len(axis.coordinates) != self.data.shape[dimension]:
                raise ValueError(
                    f"Length of axis '{axis.name}' coordinates ({len(axis.coordinates)}) "
                    f"does not match data shape along that axis ({self.data.shape[dimension]})."
                )
                
    @property
    def shape(self):
        return self.data.shape

    def animate_slice(self, filepath: str | Path, fps: int = 30):
        # TODO: Get info about units here. Add useful axis labels in general.
        
        import matplotlib.pyplot as plt
        from matplotlib import animation
        
        filepath = Path(filepath) if isinstance(filepath, str) else filepath
        if filepath.is_file() and input(f"File {filepath} already exists. Overwrite? (y/n): ").lower() != "y":
            print("Aborting animation save.")
            return
        
        m, M = self.data.min(), self.data.max()
        
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))
        
        BKCMAP = _default_cmap()
        im1 = ax1.imshow(self.data[0, :, :], cmap=BKCMAP, vmin=m, vmax=M)
        im2 = ax2.imshow(self.data[:, 0, :], cmap=BKCMAP, vmin=m, vmax=M)
        im3 = ax3.imshow(self.data[:, :, 0], cmap=BKCMAP, vmin=m, vmax=M)
        ax1.set_title("Slice: x = {self.axes[0].coordinates[0]:.2f} {self.axes[0].unit}")
        
        # fig.colorbar(im1, ax=ax1)
        # fig.colorbar(im2, ax=ax2)
        # fig.colorbar(im3, ax=ax3)
        
        def update(frame):
            im1.set_array(self.data[frame, :, :])
            im2.set_array(self.data[:, frame, :])
            im3.set_array(self.data[:, :, frame])
            ax1.set_title(f"Slice {frame}")
            
            return [im1, im2, im3]
        
        ani = animation.FuncAnimation(
            fig, update, frames=self.shape[0], interval=100, blit=True
        )

        # Note: Requires the 'pillow' library installed (pip install pillow)
        writer = animation.PillowWriter(fps=fps)
        ani.save(filepath, writer=writer)
        
    def render_vispy(
        self,
        colormap: str | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
    ):
        # TODO: This needs a docstring

        from matplotlib import colormaps, colors
        from vispy import app, scene
        from vispy.color import Colormap
        from vispy.scene.visuals import Volume

        if colormap is None:
            cmap = _default_cmap()
        else:
            cmap = colormaps[colormap]

        data = np.asarray(self.data, dtype=np.float64)
        
        # logs some info about the values in the cube. how a cube looks depends a lot on vmin and vmax
        # providing the values by the code can give some context into the orders of magnitude
        # TODO: add a nicer way to change vmin/max that doesn't require rebuilding all of the volumes
        should_debug_log_vvals = [vmin is None, vmax is None]
        data_min = data.min() if vmin is None else vmin
        data_max = data.max() if vmax is None else vmax
        if data_min >= data_max:
            raise ValueError("vmin must be smaller than vmax.")
        if np.any(should_debug_log_vvals):
            logger.debug("Found " + 
                f"vmin: {data_min}, vmax: {data_max}"
                if np.all(should_debug_log_vvals)
                else f"vmin: {data_min}"
                if should_debug_log_vvals[0]
                else f"vmax: {data_max}"
                + " from the data"
            )
        
        # Wrangle annoying data values for logarithmic normalization
        positive_data = data[data > 0] # LogNorm complains if vmin <= 0, so set the colour floor to the smallest data value > 0
        if positive_data.size == 0:
            raise ValueError("Logarithmic normalization requires at least one positive value.")

        log_vmin = positive_data.min() if vmin is None else vmin
        if log_vmin <= 0:
            raise ValueError("vmin must be positive for logarithmic normalization.")
        if vmax is None:
            data_max = positive_data.max()
        if data_max <= log_vmin:
            raise ValueError("vmax must be greater than vmin for logarithmic normalization.")
        
        log_vmin = data_max * 1e-3 # This is magic; Find a good way to set this. Was imagining a slider but idealy that'd come as part of a whole GUI
        
        # ColorBarWidget requires a VisPy Colormap. Sampling the Matplotlib
        # colormap preserves the same colors used for the volume textures.
        
        # Sample a VisPy colormap from the existing MPL colormap, to fit type requirements of the ColorBarWidget 
        vispy_cmap = Colormap(cmap(np.linspace(0.0, 1.0, 1024)))

        data_for_lin_norm = data
        lin_normalization = colors.Normalize(vmin=data_min, vmax=data_max)
        
        data_for_log_norm = np.maximum(data, log_vmin)
        log_normalization = colors.LogNorm(vmin=log_vmin, vmax=data_max)
        
        _forward = lambda x : np.log(np.log(x))
        _inverse = lambda x : np.exp(np.exp(x))
        
        data_for_loglog_norm = np.maximum(data, log_vmin)
        loglog_normalization = colors.FuncNorm((_forward, _inverse), vmin=log_vmin, vmax=data_max)
        
        normalized_lin_data = lin_normalization(data_for_lin_norm.reshape(-1)).reshape(data.shape)
        normalized_log_data = log_normalization(data_for_log_norm.reshape(-1)).reshape(data.shape)
        normalized_loglog_data = loglog_normalization(data_for_loglog_norm.reshape(-1)).reshape(data.shape)
        
        lin_vol = np.asarray(normalized_lin_data, dtype=np.float32)
        log_vol = np.asarray(normalized_log_data, dtype=np.float32)
        loglog_vol = np.asarray(normalized_loglog_data, dtype=np.float32)
    
        # Create a VisPy scene and add the volume visuals    
        canvas = scene.SceneCanvas(keys='interactive', size=(800, 600), show=True)
        canvas.measure_fps()
        # canvas.measure_fps(callback=lambda s: logger.debug(f"FPS: {s % 1.1}")) # TODO: this doesnt seem to work?
        view = canvas.central_widget.add_view()

        lin_volume = Volume(
            lin_vol,
            parent=view.scene,
            method='mip',
            cmap=vispy_cmap,
            clim=(0.0, 1.0),
        )
        log_volume = Volume(
            log_vol,
            parent=view.scene,
            method='mip',
            cmap=vispy_cmap,
            clim=(0.0, 1.0),
        )
        loglog_volume = Volume(
            loglog_vol,
            parent=view.scene,
            method="mip",
            cmap=vispy_cmap,
            clim=(0.0, 1.0),
        )
        log_volume.visible = False
        loglog_volume.visible = False
        normalization = 'linear'
        
        volume_center = (np.array(lin_vol.shape) / 2.0)[::-1]
        
        xyz_axis = add_axis(view.scene, volume_center, 10)
        
        cam1 = scene.cameras.TurntableCamera(parent=view.scene, center=volume_center, fov=60, name='Turntable')
        cam2 = scene.cameras.ArcballCamera(parent=view.scene, center=volume_center, fov=60, name='Arcball')
        view.camera = cam1

        methods = cycle(['mip', 'attenuated_mip', 'translucent', 'additive', 'average', 'iso'])
        cameras = cycle([cam1, cam2])
        
        grid = canvas.central_widget.add_grid()
        cbar = scene.ColorBarWidget(cmap=vispy_cmap, orientation='right', clim=(data_min, data_max))
        grid.add_widget(cbar)
        cbar.visible = False        

        @canvas.events.key_press.connect
        def on_key_press(event):
            if event.text == '1':
                method = next(methods)
                lin_volume.method = method
                log_volume.method = method
                loglog_volume.method = method
                print(f"Render method: {method}")
            elif event.text == '2':
                view.camera = next(cameras)
                print(view.camera.name + ' camera')
            elif event.text == '3':
                nonlocal normalization
                normalization = {'linear': 'logarithmic', 'logarithmic': 'loglog', 'loglog': 'linear'}[normalization]
                lin_volume.visible = normalization == 'linear'
                log_volume.visible = normalization == 'logarithmic'
                loglog_volume.visible = normalization == 'loglog'
                print(f"{normalization.capitalize()} normalization")
            elif event.text == '4':
                cbar.visible = not cbar.visible
            elif event.text == '5':
                xyz_axis.visible = not xyz_axis.visible
                

        app.run()

def add_axis(parent, center: np.ndarray, length: float): # no return type because vispy can't be imported in the top level scope
    from vispy.scene.visuals import XYZAxis
    pos = center + np.array([[0, 0, 0], [length, 0, 0], [0, 0, 0], [0, length, 0], [0, 0, 0], [0, 0, length]])    
    return XYZAxis(parent=parent, pos=pos, width=10)

def _default_cmap(N: int = 1024):
    import collections

    from matplotlib import colors

    # from https://github.com/brkent/datacube-display
    CDICT_BKCMAP: dict[Literal["red", "green", "blue", "alpha"], collections.abc.Sequence[tuple[float, ...]]] = {
        "red": ((0.0, 0.0, 0.0), (0.25, 0.0, 0.0), (0.5, 1.0, 1.0), (0.75, 1.0, 1.0), (1.0, 1.0, 1.0)),
        "green": ((0.0, 0.0, 0.0), (0.25, 0.0, 0.0), (0.5, 0.0, 0.0), (0.75, 1.0, 1.0), (1.0, 1.0, 1.0)),
        "blue": ((0.0, 0.0, 0.0), (0.25, 1.0, 1.0), (0.5, 0.0, 0.0), (0.75, 0.0, 0.0), (1.0, 1.0, 1.0)),
    }
    return colors.LinearSegmentedColormap("bkcmap", CDICT_BKCMAP, N)

def from_file(filename: str) -> DataCube:
    """
    Builds a `DataCube` from its data alone, in the file at `filename`, loadable using `np.load`.
    
    TODO: This is a temporary method. A save/load feature for datacubes would be ideal, but I need to figure
    out storing and actually setting the other fields on the `DataCube` first.
    """
    data = np.load(filename)
    size = data.shape[0]
    
    print("loaded data")
    
    return DataCube(
        data=data,
        axes=(
            Axis(name="x", unit="", coordinates=np.full(size, 0.0)),
            Axis(name="y", unit="", coordinates=np.full(size, 0.0)),
            Axis(name="z", unit="", coordinates=np.full(size, 0.0)),
        ),
        quantity="",
        unit="",
    )
